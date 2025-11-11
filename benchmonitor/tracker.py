"""Core orchestration logic for the benchmark tracker."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import logging
from typing import Dict, List, Optional, Sequence, Tuple

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableSerializable

from .config import TrackerConfig
from .llm_chains import (
    MetricDefinition,
    PaperBenchmarkAnalysis,
    ReportedMetric,
    build_citation_chain,
    build_metric_chain,
)
from .pdf_utils import extract_text_from_pdf_url
from .reporting import NullReporter, TrackerReporter
from .semantic_scholar import DEFAULT_PAPER_FIELDS, SemanticScholarClient

logger = logging.getLogger(__name__)

SEARCH_FIELDS = DEFAULT_PAPER_FIELDS + ("paperId",)


@dataclass(slots=True)
class BenchmarkEntry:
    paper_id: str
    title: str
    year: Optional[int]
    reported_metrics: Dict[str, str]
    alternative_metrics: List[str]
    notes: str
    url: Optional[str] = None


@dataclass(slots=True)
class BenchmarkReport:
    benchmark_name: str
    original_paper: dict
    metrics: List[MetricDefinition]
    entries: List[BenchmarkEntry]
    table_markdown: str


class BenchmarkTracker:
    """Coordinates API calls, PDF parsing, and LangChain prompts."""

    def __init__(
        self,
        *,
        llm: Optional[BaseChatModel] = None,
        config: Optional[TrackerConfig] = None,
        client: Optional[SemanticScholarClient] = None,
        metric_chain: Optional[RunnableSerializable] = None,
        citation_chain: Optional[RunnableSerializable] = None,
        reporter: Optional[TrackerReporter] = None,
    ) -> None:
        self.config = config or TrackerConfig.from_env()
        self.client = client or SemanticScholarClient(
            api_key=self.config.semantic_scholar_api_key,
            timeout=self.config.request_timeout,
        )
        if metric_chain is None:
            if llm is None:
                raise ValueError("llm is required when metric_chain is not provided.")
            metric_chain = build_metric_chain(llm)
        if citation_chain is None:
            if llm is None:
                raise ValueError("llm is required when citation_chain is not provided.")
            citation_chain = build_citation_chain(llm)
        self.metric_chain = metric_chain
        self.citation_chain = citation_chain
        self.reporter = reporter or NullReporter()

    def analyze_benchmark(
        self, benchmark_name: str, *, original_paper: Optional[dict] = None
    ) -> BenchmarkReport:
        self.reporter.log_start(benchmark_name)
        if original_paper is None:
            original = self._locate_original_paper(benchmark_name)
        else:
            original = original_paper
        self.reporter.log_original_paper(original)
        metrics = self._extract_metrics(benchmark_name, original)
        metric_lookup = {m.name.lower(): m.name for m in metrics}
        entries: List[BenchmarkEntry] = []
        self.reporter.log_metric_schema(metrics)

        citations = list(
            self.client.iter_citations(
                original["paperId"],
                limit=self.config.max_citations,
                fields=DEFAULT_PAPER_FIELDS,
            )
        )
        total = len(citations)
        self.reporter.log_citation_total(total if self.config.max_citations else total or 0)
        processed_entries = self._process_citations_parallel(
            benchmark_name, metric_lookup, citations, metrics
        )
        entries.extend(processed_entries)

        table = self._build_markdown_table(metrics, entries)
        self.reporter.log_completion(metrics, entries, table)
        return BenchmarkReport(
            benchmark_name=benchmark_name,
            original_paper=original,
            metrics=metrics,
            entries=entries,
            table_markdown=table,
        )

    def _locate_original_paper(self, benchmark_name: str) -> dict:
        results = self.search_benchmark_candidates(benchmark_name, limit=5)
        if not results:
            raise RuntimeError(f"No Semantic Scholar results for '{benchmark_name}'.")
        logger.info("Selected %s as the benchmark paper", results[0].get("title"))
        return results[0]

    def search_benchmark_candidates(
        self, benchmark_name: str, *, limit: int = 10
    ) -> List[dict]:
        query = benchmark_name.strip()
        return self.client.search_papers(query, limit=limit, fields=SEARCH_FIELDS)

    def fetch_paper_by_id(self, paper_id: str) -> dict:
        return self.client.get_paper(paper_id, fields=SEARCH_FIELDS)

    def _extract_metrics(self, benchmark_name: str, paper: dict) -> List[MetricDefinition]:
        text = self._prepare_text(paper)
        if not text:
            raise RuntimeError("Unable to retrieve text for the benchmark paper.")
        response = self.metric_chain.invoke(
            {
                "benchmark_name": benchmark_name,
                "paper_title": paper.get("title", ""),
                "paper_text": text,
            }
        )
        if not response.metrics:
            raise RuntimeError("LLM could not identify metrics for the benchmark.")
        return response.metrics

    def _analyze_citation(
        self,
        benchmark_name: str,
        metric_lookup: Dict[str, str],
        paper: dict,
    ) -> tuple[Optional[BenchmarkEntry], str]:
        text = self._prepare_text(paper)
        if not text:
            return None, "No accessible text"
        metric_names_str = ", ".join(metric_lookup.values()) or "(no metrics)"
        analysis: PaperBenchmarkAnalysis = self.citation_chain.invoke(
            {
                "benchmark_name": benchmark_name,
                "metric_names": metric_names_str,
                "paper_title": paper.get("title", ""),
                "paper_text": text,
            }
        )
        if not analysis.uses_benchmark:
            return None, "Does not report benchmark"
        reported = self._normalize_metrics(metric_lookup, analysis.reported_metrics)
        alt_metrics = list(analysis.alternative_metrics)
        for metric in analysis.reported_metrics:
            canonical = self._maybe_map_metric(metric.name, metric_lookup)
            if canonical is None:
                formatted = self._format_metric(metric)
                if formatted:
                    alt_metrics.append(formatted)
        entry = BenchmarkEntry(
            paper_id=paper.get("paperId", ""),
            title=paper.get("title", "Unnamed"),
            year=paper.get("year"),
            reported_metrics=reported,
            alternative_metrics=alt_metrics,
            notes=analysis.notes.strip(),
            url=paper.get("url"),
        )
        return entry, "Reported benchmark"

    def _process_citations_parallel(
        self,
        benchmark_name: str,
        metric_lookup: Dict[str, str],
        citations: Sequence[dict],
        metrics: Sequence[MetricDefinition],
    ) -> List[BenchmarkEntry]:
        entries: List[BenchmarkEntry] = []
        if not citations:
            return entries
        worker_count = max(1, self.config.citation_workers)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_index = {
                executor.submit(
                    self._analyze_citation,
                    benchmark_name,
                    metric_lookup,
                    paper,
                ): index
                for index, paper in enumerate(citations, start=1)
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                paper = citations[index - 1]
                try:
                    entry, reason = future.result()
                except Exception as exc:  # noqa: BLE001
                    self.reporter.log_citation_skip(
                        index, paper, f"Error during analysis: {exc}"
                    )
                    continue
                self.reporter.log_citation_fetch(index, paper)
                if entry:
                    entries.append(entry)
                    self.reporter.log_entry_added(entry, metrics, entries)
                else:
                    self.reporter.log_citation_skip(index, paper, reason)
        return entries

    def _normalize_metrics(
        self,
        metric_lookup: Dict[str, str],
        reported_metrics: Sequence[ReportedMetric],
    ) -> Dict[str, str]:
        mapped: Dict[str, str] = {}
        for metric in reported_metrics:
            canonical = self._maybe_map_metric(metric.name, metric_lookup)
            if canonical:
                mapped[canonical] = self._format_metric(metric)
        return mapped

    @staticmethod
    def _maybe_map_metric(name: str, metric_lookup: Dict[str, str]) -> Optional[str]:
        normalized = name.strip().lower()
        return metric_lookup.get(normalized)

    @staticmethod
    def _format_metric(metric: ReportedMetric) -> str:
        parts = [metric.value.strip()]
        if metric.units:
            parts[-1] = f"{parts[-1]} {metric.units.strip()}"
        if metric.details:
            parts.append(f"({metric.details.strip()})")
        return " ".join(filter(None, parts)).strip()

    def _prepare_text(self, paper: dict) -> Optional[str]:
        pdf_url = None
        pdf_field = paper.get("openAccessPdf")
        if isinstance(pdf_field, dict):
            pdf_url = pdf_field.get("url")
        elif isinstance(pdf_field, str):
            pdf_url = pdf_field
        text = None
        if pdf_url:
            text = extract_text_from_pdf_url(
                pdf_url,
                max_pages=self.config.pdf_max_pages,
                timeout=self.config.request_timeout,
            )
        if not text:
            text = paper.get("abstract")
        if not text:
            return None
        cleaned = text.replace("\x00", " ").strip()
        return cleaned[: self.config.pdf_char_limit]

    @staticmethod
    def _build_markdown_table(
        metrics: Sequence[MetricDefinition],
        entries: Sequence[BenchmarkEntry],
    ) -> str:
        if not entries:
            return "No citing papers reported the benchmark yet."
        metric_names = [metric.name for metric in metrics]
        header = ["Paper", "Year", *metric_names, "Alternative Metrics", "Notes"]
        separator = ["---"] * len(header)
        lines = [" | ".join(header), " | ".join(separator)]
        for entry in entries:
            title = entry.title
            if entry.url:
                title = f"[{title}]({entry.url})"
            row = [title, str(entry.year or "?")]
            for metric_name in metric_names:
                row.append(entry.reported_metrics.get(metric_name, ""))
            row.append("; ".join(entry.alternative_metrics))
            row.append(entry.notes)
            lines.append(" | ".join(row))
        return "\n".join(lines)
