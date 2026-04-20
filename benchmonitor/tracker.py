"""Core orchestration logic for the benchmark tracker."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from io import BytesIO
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
import requests

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - optional dependency
    PdfReader = None

from .config import TrackerConfig
from .llm_chains import (
    BenchmarkRelevance,
    MetricDefinition,
    PaperApproachRanking,
    PaperBenchmarkAnalysis,
    RankedApproachSummary,
    ReportedMetric,
    get_benchmark_identity_prompt_parser,
    get_citation_prompt_parser,
    get_metric_prompt_parser,
    get_ranking_prompt_parser,
    get_relevance_prompt_parser,
)
from .openai_responses import OpenAIResponsesClient
from .reporting import NullReporter, TrackerReporter
from .semantic_scholar import DEFAULT_PAPER_FIELDS, SemanticScholarClient

logger = logging.getLogger(__name__)

SEARCH_FIELDS = DEFAULT_PAPER_FIELDS + ("paperId",)
ERROR_PREVIEW_LIMIT = 4000


@dataclass(slots=True)
class BenchmarkEntry:
    paper_id: str
    title: str
    year: Optional[int]
    approach_results: List["ApproachResult"]
    alternative_metrics: List[str]
    notes: str
    url: Optional[str] = None
    authors: List[str] = field(default_factory=list)


@dataclass(slots=True)
class ApproachResult:
    approach: str
    metrics: Dict[str, List[str]]
    notes: str = ""
    rank: int = 0


@dataclass(slots=True)
class BenchmarkReport:
    benchmark_name: str
    original_paper: dict
    metrics: List[MetricDefinition]
    entries: List[BenchmarkEntry]
    table_markdown: str


class BenchmarkTracker:
    """Coordinates API calls and LangChain prompts with PDF attachments."""

    def __init__(
        self,
        *,
        llm: Optional[BaseChatModel] = None,
        responses_client: Optional[OpenAIResponsesClient] = None,
        config: Optional[TrackerConfig] = None,
        client: Optional[SemanticScholarClient] = None,
        reporter: Optional[TrackerReporter] = None,
    ) -> None:
        self.config = config or TrackerConfig.from_env()
        self.client = client or SemanticScholarClient(
            api_key=self.config.semantic_scholar_api_key,
            timeout=self.config.request_timeout,
        )
        self.use_responses = responses_client is not None or self.config.use_openai_responses
        if self.use_responses:
            self.responses_client = responses_client or OpenAIResponsesClient(
                model=self.config.llm_model or "gpt-4o-mini"
            )
            self.llm = None
        else:
            if llm is None:
                raise ValueError("A LangChain chat model must be provided when OpenAI Responses mode is disabled.")
            self.llm = llm
            self.responses_client = None
        self.metric_prompt, self.metric_parser = get_metric_prompt_parser()
        self.citation_prompt, self.citation_parser = get_citation_prompt_parser()
        self.relevance_prompt, self.relevance_parser = get_relevance_prompt_parser()
        self.ranking_prompt, self.ranking_parser = get_ranking_prompt_parser()
        self.identity_prompt, self.identity_parser = get_benchmark_identity_prompt_parser()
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
        self.reporter.log_metric_extraction_start(original)
        metrics = self._extract_metrics(benchmark_name, original)
        detected_name = self._identify_benchmark_name(benchmark_name, original)
        if detected_name and detected_name.strip():
            current_lower = benchmark_name.strip().lower()
            detected_lower = detected_name.strip().lower()
            if not current_lower or detected_lower != current_lower:
                benchmark_name = detected_name.strip()
                self.reporter.log_benchmark_name_update(benchmark_name)
        self.reporter.log_metric_extraction_complete(original, len(metrics))
        metric_lookup = {m.name.lower(): m.name for m in metrics}
        entries: List[BenchmarkEntry] = []
        self.reporter.log_metric_schema(metrics)

        # Always analyze the benchmark's original paper first
        self.reporter.log_citation_fetch(0, original)
        original_entry: Optional[BenchmarkEntry] = None
        original_reason: str = "No benchmark metrics extracted"
        try:
            original_entry, original_reason = self._analyze_citation(
                benchmark_name,
                metric_lookup,
                original,
                force_process=True,
            )
        except Exception as exc:  # noqa: BLE001
            self.reporter.log_failure(exc)
            self.reporter.log_citation_skip(
                0,
                original,
                f"Error during analysis: {exc}",
            )
        else:
            if original_entry:
                original_entry = self._rank_entry_with_llm(benchmark_name, metrics, original_entry)
                entries.append(original_entry)
                self.reporter.log_entry_added(0, original_entry, metrics, entries)
            else:
                self.reporter.log_citation_skip(0, original, original_reason)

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
        self.reporter.log_paper_lookup_start(benchmark_name, 5)
        results = self.search_benchmark_candidates(benchmark_name, limit=5)
        self.reporter.log_paper_lookup_complete(benchmark_name, len(results))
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
        text, file_urls = self._prepare_context(paper)
        if not text and not (self.use_responses and file_urls):
            raise RuntimeError("Unable to gather context for the benchmark paper.")
        prompt_vars = {
            "benchmark_name": benchmark_name,
            "paper_title": paper.get("title", ""),
            "paper_text": text or "Refer to the attached PDF for full details.",
        }
        raw = self._invoke_prompt(self.metric_prompt, prompt_vars, file_urls, parser=self.metric_parser)
        response = self._parse_llm_output(self.metric_parser, raw, "metric extraction")
        if not response.metrics:
            raise RuntimeError("LLM could not identify metrics for the benchmark.")
        return response.metrics

    def _identify_benchmark_name(self, fallback_name: str, paper: dict) -> Optional[str]:
        text, file_urls = self._prepare_context(paper)
        if not text and not (self.use_responses and file_urls):
            return None
        prompt_vars = {
            "fallback_name": fallback_name,
            "paper_title": paper.get("title", ""),
            "paper_text": text or "Refer to the attached PDF.",
        }
        try:
            raw = self._invoke_prompt(
                self.identity_prompt,
                prompt_vars,
                file_urls,
                parser=self.identity_parser,
            )
            identity = self._parse_llm_output(self.identity_parser, raw, "benchmark naming")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Benchmark name identification failed: %s", exc)
            return None

        name = getattr(identity, "benchmark_name", None)
        if not isinstance(name, str):
            return None
        cleaned = name.strip()
        if not cleaned:
            return None
        fallback_normalized = fallback_name.strip().lower()
        if fallback_normalized and cleaned.lower() == fallback_normalized:
            return fallback_name.strip() or cleaned
        return cleaned

    def _analyze_citation(
        self,
        benchmark_name: str,
        metric_lookup: Dict[str, str],
        paper: dict,
        *,
        force_process: bool = False,
    ) -> tuple[Optional[BenchmarkEntry], str]:
        abstract = paper.get("abstract")
        screening_text = None
        screening_source = None
        if abstract:
            screening_text = abstract
            screening_source = "abstract"
        elif paper.get("openAccessPdf"):
            first_page = self._extract_pdf_first_page(paper.get("openAccessPdf"))
            if first_page:
                screening_text = first_page
                screening_source = "first page of PDF"

        screening_enabled = getattr(self.config, "skip_abstract_screening", True)
        if screening_text and not force_process and screening_enabled:
            should_run, reason = self._should_process_citation(benchmark_name, paper, screening_text)
            if not should_run:
                reason_text = reason or f"{screening_source or 'Screening'} suggests no benchmark experiments"
                return None, reason_text

        text, file_urls = self._prepare_context(paper)
        if not text and not (self.use_responses and file_urls):
            return None, "No accessible text"
        metric_names_str = ", ".join(metric_lookup.values()) or "(no metrics)"
        prompt_vars = {
            "benchmark_name": benchmark_name,
            "metric_names": metric_names_str,
            "paper_title": paper.get("title", ""),
            "paper_text": text or "Refer to the attached PDF for details.",
        }
        raw = self._invoke_prompt(self.citation_prompt, prompt_vars, file_urls, parser=self.citation_parser)
        analysis = self._parse_llm_output(self.citation_parser, raw, "citation analysis")
        if not analysis.uses_benchmark:
            return None, "Does not report benchmark"
        alt_metrics = list(analysis.alternative_metrics)
        approach_results: List[ApproachResult] = []
        for result in analysis.method_results:
            metrics, extras = self._map_metrics_for_approach(metric_lookup, result.metrics)
            if extras:
                for value in extras:
                    alt_metrics.append(f"{result.approach}: {value}")
            if metrics or (result.notes and result.notes.strip()):
                approach_results.append(
                    ApproachResult(
                        approach=result.approach.strip() or "Unnamed approach",
                        metrics=metrics,
                        notes=result.notes.strip() if result.notes else "",
                        rank=0,
                    )
                )

        if not approach_results and not alt_metrics:
            return None, "No benchmark metrics extracted"

        author_names: List[str] = []
        for author in paper.get("authors") or []:
            if isinstance(author, dict):
                name = author.get("name")
            elif isinstance(author, str):
                name = author
            else:
                name = None
            if name:
                author_names.append(name)

        entry = BenchmarkEntry(
            paper_id=paper.get("paperId", ""),
            title=paper.get("title", "Unnamed"),
            year=paper.get("year"),
            approach_results=approach_results,
            alternative_metrics=alt_metrics,
            notes=analysis.notes.strip(),
            url=paper.get("url"),
            authors=author_names,
        )
        return entry, "Reported benchmark"

    def _should_process_citation(
        self,
        benchmark_name: str,
        paper: dict,
        text: str,
    ) -> tuple[bool, str]:
        prompt_vars = {
            "benchmark_name": benchmark_name,
            "paper_title": paper.get("title", ""),
            "paper_abstract": text[: self.config.pdf_char_limit],
        }
        raw = self._invoke_prompt(self.relevance_prompt, prompt_vars, None, parser=self.relevance_parser)
        result = self._parse_llm_output(self.relevance_parser, raw, "relevance screening")
        return bool(result.likely_reports), result.reason.strip()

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
            future_to_index = {}
            for index, paper in enumerate(citations, start=1):
                self.reporter.log_citation_fetch(index, paper)
                future = executor.submit(
                    self._analyze_citation,
                    benchmark_name,
                    metric_lookup,
                    paper,
                    force_process=False,
                )
                future_to_index[future] = index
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
                if entry:
                    entry = self._rank_entry_with_llm(benchmark_name, metrics, entry)
                    entries.append(entry)
                    self.reporter.log_entry_added(index, entry, metrics, entries)
                else:
                    self.reporter.log_citation_skip(index, paper, reason)
        return entries

    def _map_metrics_for_approach(
        self,
        metric_lookup: Dict[str, str],
        reported_metrics: Sequence[ReportedMetric],
    ) -> Tuple[Dict[str, List[str]], List[str]]:
        grouped: Dict[str, List[str]] = defaultdict(list)
        extras: List[str] = []
        for metric in reported_metrics:
            formatted = self._format_metric(metric)
            if not formatted:
                continue
            canonical = self._maybe_map_metric(metric.name, metric_lookup)
            if canonical:
                grouped[canonical].append(formatted)
            else:
                extras.append(formatted)
        return dict(grouped), extras

    def _rank_entry_with_llm(
        self,
        benchmark_name: str,
        metrics: Sequence[MetricDefinition],
        entry: BenchmarkEntry,
    ) -> BenchmarkEntry:
        if not entry.approach_results:
            return entry
        metric_names = ", ".join(metric.name for metric in metrics) or "Unspecified"
        approach_blocks: List[str] = []
        entry_note = entry.notes.strip() if entry.notes else ""
        for approach in entry.approach_results:
            metric_lines: List[str] = []
            for metric_name, values in approach.metrics.items():
                cleaned_values = [value.strip() for value in values if value and value.strip()]
                value_text = "; ".join(cleaned_values) if cleaned_values else "n/a"
                metric_lines.append(f"    - {metric_name}: {value_text}")
            if not metric_lines:
                metric_lines.append("    - (no metrics reported)")
            existing_notes_parts: List[str] = []
            if approach.notes:
                existing_notes_parts.append(approach.notes.strip())
            if entry_note:
                existing_notes_parts.append(entry_note)
            existing_notes = " ".join(existing_notes_parts) if existing_notes_parts else "None"
            metrics_block = "\n".join(metric_lines)
            approach_blocks.append(
                f"- Approach: {approach.approach}\n"
                f"  Metrics:\n{metrics_block}\n"
                f"  Existing notes: {existing_notes}"
            )
        if entry.alternative_metrics:
            alt_text = "; ".join(entry.alternative_metrics)
            approach_blocks.append(f"- Alternative metrics mentioned: {alt_text}")
        approach_summaries = "\n".join(approach_blocks)

        try:
            raw = self._invoke_prompt(
                self.ranking_prompt,
                {
                    "benchmark_name": benchmark_name,
                    "paper_title": entry.title,
                    "paper_year": entry.year or "?",
                    "metric_names": metric_names,
                    "approach_summaries": approach_summaries,
                },
                None,
                parser=self.ranking_parser,
            )
            ranking: PaperApproachRanking = self._parse_llm_output(
                self.ranking_parser, raw, "approach ranking"
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to rank approaches for paper %s (%s): %s",
                entry.paper_id,
                entry.title,
                exc,
            )
            for index, approach in enumerate(entry.approach_results, start=1):
                if not approach.rank:
                    approach.rank = index
            return entry

        used_ids: set[int] = set()
        ordered: List[ApproachResult] = []
        ranking_items: List[RankedApproachSummary] = ranking.ranked_approaches or []
        for summary in ranking_items:
            target = None
            normalized = summary.approach.strip().lower()
            for candidate in entry.approach_results:
                if id(candidate) in used_ids:
                    continue
                if candidate.approach.strip().lower() == normalized:
                    target = candidate
                    break
            if target is None:
                continue
            target.rank = summary.rank
            if summary.notes and summary.notes.strip():
                target.notes = summary.notes.strip()
            ordered.append(target)
            used_ids.add(id(target))

        remaining = [candidate for candidate in entry.approach_results if id(candidate) not in used_ids]
        next_rank = len(ordered) + 1
        for candidate in remaining:
            if not candidate.rank:
                candidate.rank = next_rank
            next_rank += 1
        ordered.extend(remaining)
        entry.approach_results = ordered
        return entry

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

    def _prepare_context(self, paper: dict) -> Tuple[Optional[str], List[str]]:
        pdf_url = None
        pdf_field = paper.get("openAccessPdf")
        if isinstance(pdf_field, dict):
            pdf_url = pdf_field.get("url")
        elif isinstance(pdf_field, str):
            pdf_url = pdf_field

        attachments: List[str] = []
        if pdf_url:
            attachments.append(pdf_url)

        text = paper.get("abstract")
        if text:
            text = text.replace("\x00", " ").strip()
            text = text[: self.config.pdf_char_limit]
        elif attachments:
            first_page = self._extract_pdf_first_page(pdf_url)
            if first_page:
                text = first_page
            elif not self.use_responses:
                text = "See attached PDF."
        else:
            text = None
        return text, attachments

    def _extract_pdf_first_page(self, url: Optional[str]) -> Optional[str]:
        if isinstance(url, dict):
            url = url.get("url")
        if not url:
            return None
        if "http" not in url:
            return None
        if PdfReader is None:
            return None
        try:
            response = requests.get(url, timeout=self.config.request_timeout)
            response.raise_for_status()
            reader = PdfReader(BytesIO(response.content))
            if not reader.pages:
                return None
            page = reader.pages[0]
            extracted = page.extract_text() or ""
            extracted = extracted.replace("\x00", " ").strip()
            if not extracted:
                return None
            return extracted[: self.config.pdf_char_limit]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load first page from %s: %s", url, exc)
            return None

    def _parse_llm_output(self, parser, raw: Any, context: str):
        target_model = getattr(parser, "pydantic_object", None)
        if target_model is not None and isinstance(raw, target_model):
            return raw

        try:
            return parser.parse(raw)
        except OutputParserException as exc:
            if isinstance(raw, BaseModel):
                cleaned = raw.model_dump_json()
            else:
                cleaned = (raw or "")
            cleaned_stripped = cleaned.strip()
            if cleaned_stripped:
                logger.error(
                    "LLM %s output parsing failed. Raw output:\n%s",
                    context,
                    cleaned,
                )
                preview = (
                    cleaned_stripped
                    if len(cleaned_stripped) <= ERROR_PREVIEW_LIMIT
                    else f"{cleaned_stripped[:ERROR_PREVIEW_LIMIT]}…"
                )
            else:
                logger.error("LLM %s output parsing failed. Raw output was empty.", context)
                preview = "<empty response>"
            raise RuntimeError(
                f"Failed to parse {context} output from LLM:\n{preview}"
            ) from exc

    def _invoke_prompt(
        self,
        prompt: ChatPromptTemplate,
        variables: Dict[str, str],
        file_urls: Optional[List[str]],
        parser=None,
    ) -> Any:
        prompt_value = prompt.format_prompt(**variables)
        messages = prompt_value.to_messages()
        if self.use_responses:
            payload = self._messages_to_responses_messages(messages, file_urls)
            pydantic_type = getattr(parser, "pydantic_object", None) if parser else None
            return self.responses_client.run(payload, pydantic_type=pydantic_type)
        normalized_messages = []
        for message in messages:
            if isinstance(message, HumanMessage) and isinstance(message.content, str):
                normalized_messages.append(
                    HumanMessage(content=[{"type": "text", "text": message.content}])
                )
            else:
                normalized_messages.append(message)
        response = self.llm.invoke(normalized_messages)
        content = response.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts: List[str] = []
            for chunk in content:
                if isinstance(chunk, dict):
                    text_parts.append(chunk.get("text", ""))
                else:
                    text_parts.append(str(chunk))
            return "\n".join(filter(None, text_parts))
        return str(content)

    def _messages_to_responses_messages(
        self, messages: List[HumanMessage], file_urls: Optional[List[str]]
    ) -> List[dict]:
        payload: List[dict] = []
        for msg in messages:
            role = self._map_role(msg)
            blocks = self._message_to_response_blocks(msg, role)
            payload.append({"role": role, "content": blocks})

        if file_urls:
            for item in reversed(payload):
                if item["role"] == "user":
                    item["content"].extend(
                        [{"type": "input_file", "file_url": url} for url in file_urls]
                    )
                    break
        return payload

    @staticmethod
    def _map_role(message):
        if message.type == "system":
            return "system"
        if message.type == "ai":
            return "assistant"
        return "user"

    def _message_to_response_blocks(self, message, role: str):
        content = message.content
        if isinstance(content, str):
            return [{"type": "input_text", "text": content}]
        blocks = []
        for chunk in content:
            if isinstance(chunk, dict):
                blocks.append(chunk)
            else:
                blocks.append({"type": "input_text", "text": str(chunk)})
        return blocks

    @staticmethod
    def _build_markdown_table(
        metrics: Sequence[MetricDefinition],
        entries: Sequence[BenchmarkEntry],
    ) -> str:
        if not entries:
            return "No citing papers reported the benchmark yet."
        metric_names = [metric.name for metric in metrics]
        header = ["Paper", "Year", "Approach", *metric_names, "Alternative Metrics", "Notes"]
        separator = ["---"] * len(header)
        lines = [" | ".join(header), " | ".join(separator)]
        for entry in entries:
            title = entry.title
            if entry.url:
                title = f"[{title}]({entry.url})"
            if entry.approach_results:
                first_row = True
                for approach in entry.approach_results:
                    paper_cell = title if first_row else ""
                    year_cell = str(entry.year or "?") if first_row else ""
                    alt_cell = "; ".join(entry.alternative_metrics) if first_row else ""
                    notes_parts: List[str] = []
                    if approach.notes:
                        notes_parts.append(approach.notes)
                    if first_row and entry.notes:
                        notes_parts.append(entry.notes)
                    metric_cells = [
                        "; ".join(approach.metrics.get(metric_name, [])) or ""
                        for metric_name in metric_names
                    ]
                    row = [
                        paper_cell,
                        year_cell,
                        approach.approach,
                        *metric_cells,
                        alt_cell,
                        " | ".join(notes_parts),
                    ]
                    lines.append(" | ".join(row))
                    first_row = False
            else:
                row = [
                    title,
                    str(entry.year or "?"),
                    "-",
                    *["" for _ in metric_names],
                    "; ".join(entry.alternative_metrics),
                    entry.notes,
                ]
                lines.append(" | ".join(row))
        return "\n".join(lines)
