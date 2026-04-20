"""Streaming reporter that relays tracker events to queues and database."""
from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Callable, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from ..reporting import TrackerReporter
from ..tracker import BenchmarkEntry, MetricDefinition
from . import models

EventCallback = Callable[[dict], None]


PLACEHOLDER_METRIC_NAME = "__no_metrics__"


class StreamingReporter(TrackerReporter):
    """Reporter that persists results and streams incremental updates."""

    def __init__(
        self,
        run_id: UUID,
        db: Session,
        publish_event: EventCallback,
    ) -> None:
        self.run_id = run_id
        self.db = db
        self.publish_event = publish_event

    # Helper utilities -----------------------------------------------------

    @staticmethod
    def _clean_value(value):
        if isinstance(value, str):
            return value.replace("\x00", "")
        if isinstance(value, list):
            return [StreamingReporter._clean_value(item) for item in value]
        if isinstance(value, dict):
            return {key: StreamingReporter._clean_value(val) for key, val in value.items()}
        return value

    @staticmethod
    def _extract_author_names(paper: dict) -> list[str]:
        authors: list[str] = []
        for author in paper.get("authors") or []:
            if isinstance(author, dict):
                name = author.get("name")
            elif isinstance(author, str):
                name = author
            else:
                name = None
            if name:
                authors.append(name)
        return authors

    def _emit(self, event: dict) -> None:
        cleaned = self._clean_value(event) or {}
        cleaned["run_id"] = str(self.run_id)
        self.publish_event(cleaned)

    def _ensure_paper(self, paper: dict) -> models.Paper:
        paper_id = paper.get("paperId") or paper.get("paper_id")
        if not paper_id:
            raise ValueError("Paper payload must include paperId")
        instance = self.db.get(models.Paper, paper_id)
        if not instance:
            instance = models.Paper(
                id=paper_id,
                title=self._clean_value(paper.get("title") or "Unknown"),
                year=paper.get("year"),
                venue=self._clean_value(paper.get("venue")),
                url=self._clean_value(paper.get("url")),
                abstract=self._clean_value(paper.get("abstract")),
            )
            self.db.add(instance)
        else:
            instance.title = self._clean_value(paper.get("title") or instance.title)
            instance.year = paper.get("year")
            instance.venue = self._clean_value(paper.get("venue")) or instance.venue
            instance.url = self._clean_value(paper.get("url")) or instance.url
            instance.abstract = self._clean_value(paper.get("abstract")) or instance.abstract
        self.db.flush()
        return instance

    def _upsert_progress(
        self,
        index: int,
        paper: dict,
        status: str,
        reason: str | None = None,
    ) -> None:
        progress = (
            self.db.query(models.RunProgress)
            .filter_by(run_id=self.run_id, citation_index=index)
            .one_or_none()
        )
        authors = self._clean_value(self._extract_author_names(paper))
        if progress is None:
            progress = models.RunProgress(
                run_id=self.run_id,
                citation_index=index,
            )
            self.db.add(progress)

        progress.paper_id = paper.get("paperId") or paper.get("paper_id")
        progress.title = self._clean_value(paper.get("title"))
        progress.venue = self._clean_value(paper.get("venue"))
        progress.url = self._clean_value(
            paper.get("url") or (paper.get("openAccessPdf") or {}).get("url")
        )
        progress.year = paper.get("year")
        progress.authors = authors or []
        progress.status = status
        if reason is not None:
            progress.reason = self._clean_value(reason)
        self.db.flush()

    # Reporter interface ---------------------------------------------------

    def log_start(self, benchmark_name: str) -> None:
        benchmark_clean = self._clean_value(benchmark_name) or benchmark_name
        run = self.db.get(models.Run, self.run_id)
        if run:
            run.status = "running"
            run.started_at = datetime.utcnow()
            run.benchmark = benchmark_clean
        self._emit({"type": "status", "message": f"Starting benchmark {benchmark_clean}"})

    def log_benchmark_name_update(self, benchmark_name: str) -> None:
        cleaned = self._clean_value(benchmark_name)
        if not cleaned:
            return
        run = self.db.get(models.Run, self.run_id)
        if run:
            run.benchmark = cleaned
            self.db.flush()
        self._emit({"type": "benchmark_name", "name": cleaned})

    def log_original_paper(self, paper: dict) -> None:
        run = self.db.get(models.Run, self.run_id)
        if run:
            run.original_paper_id = paper.get("paperId")
            paper_row = self._ensure_paper(paper)
            self.db.merge(
                models.RunPaper(run_id=self.run_id, paper_id=paper_row.id)
            )
        self._emit(
            {
                "type": "original_paper",
                "paper": {
                    "id": paper.get("paperId"),
                    "title": paper.get("title"),
                    "year": paper.get("year"),
                    "url": paper.get("url"),
                    "venue": self._clean_value(paper.get("venue")),
                    "authors": self._clean_value(self._extract_author_names(paper)),
                },
            }
        )

    def log_metric_schema(self, metrics: Sequence[MetricDefinition]) -> None:
        self._emit(
            {
                "type": "metrics_schema",
                "metrics": [metric.model_dump() for metric in metrics],
            }
        )

    def log_paper_lookup_start(self, benchmark_name: str, limit: int) -> None:
        benchmark_clean = self._clean_value(benchmark_name) or benchmark_name
        self._emit(
            {
                "type": "status",
                "message": f"Searching Semantic Scholar for '{benchmark_clean}' (showing up to {limit} results)...",
            }
        )
        self._emit(
            {
                "type": "paper_lookup",
                "phase": "start",
                "benchmark": benchmark_clean,
                "limit": limit,
            }
        )

    def log_paper_lookup_complete(self, benchmark_name: str, count: int) -> None:
        benchmark_clean = self._clean_value(benchmark_name) or benchmark_name
        self._emit(
            {
                "type": "status",
                "message": f"Semantic Scholar returned {count} candidate paper{'s' if count != 1 else ''} for '{benchmark_clean}'.",
            }
        )
        self._emit(
            {
                "type": "paper_lookup",
                "phase": "complete",
                "benchmark": benchmark_clean,
                "count": count,
            }
        )

    def log_metric_extraction_start(self, paper: dict) -> None:
        title = self._clean_value(paper.get("title") or "Unknown")
        self._emit(
            {
                "type": "status",
                "message": f"Extracting benchmark metrics from '{title}'...",
            }
        )

    def log_metric_extraction_complete(self, paper: dict, metric_count: int) -> None:
        title = self._clean_value(paper.get("title") or "Unknown")
        suffix = "s" if metric_count != 1 else ""
        self._emit(
            {
                "type": "status",
                "message": f"Finished extracting {metric_count} metric{suffix} from '{title}'.",
            }
        )

    def log_citation_total(self, count: int) -> None:
        self._emit({"type": "status", "message": f"Scanning up to {count} citing papers"})
        self._emit({"type": "citation_total", "count": count})

    def log_citation_fetch(self, index: int, paper: dict) -> None:
        self._upsert_progress(index, paper, "analyzing")
        self._emit(
            {
                "type": "citation",
                "index": index,
                "paper": {
                    "id": paper.get("paperId"),
                    "title": paper.get("title"),
                    "year": paper.get("year"),
                    "venue": self._clean_value(paper.get("venue")),
                    "url": self._clean_value(
                        paper.get("url") or (paper.get("openAccessPdf") or {}).get("url")
                    ),
                    "authors": self._clean_value(self._extract_author_names(paper)),
                },
            }
        )

    def log_citation_skip(self, index: int, paper: dict, reason: str) -> None:
        run = self.db.get(models.Run, self.run_id)
        skip_mode = True
        if run and hasattr(run, "skip_abstract"):
            skip_mode = bool(run.skip_abstract)
        normalized_reason = (reason or "").strip().lower()
        is_no_report = normalized_reason == "does not report benchmark"
        status = "skipped"
        if not skip_mode and is_no_report:
            status = "no_report"

        self._upsert_progress(index, paper, status, reason=reason)
        self._emit(
            {
                "type": "citation_skip",
                "index": index,
                "paper_id": paper.get("paperId"),
                "title": self._clean_value(paper.get("title")),
                "year": paper.get("year"),
                "venue": self._clean_value(paper.get("venue")),
                "url": self._clean_value(
                    paper.get("url") or (paper.get("openAccessPdf") or {}).get("url")
                ),
                "authors": self._clean_value(self._extract_author_names(paper)),
                "reason": reason,
                "status": status,
            }
        )

    def log_entry_added(
        self,
        citation_index: int,
        entry: BenchmarkEntry,
        metrics: Sequence[MetricDefinition],
        entries: Sequence[BenchmarkEntry],
    ) -> None:
        paper_row = self._ensure_paper(
            {
                "paperId": entry.paper_id,
                "title": entry.title,
                "year": entry.year,
                "url": entry.url,
                "abstract": None,
            }
        )
        self.db.merge(
            models.RunPaper(run_id=self.run_id, paper_id=paper_row.id)
        )
        self.db.flush()
        aggregate: dict[tuple[str, str, str], list[str]] = {}
        metadata: dict[tuple[str, str, str], dict] = {}
        for approach in entry.approach_results:
            for metric_name, values in approach.metrics.items():
                key = (entry.paper_id, approach.approach, metric_name)
                aggregate.setdefault(key, [])
                aggregate[key].extend(values)
                metadata[key] = {
                    "alternative_metrics": entry.alternative_metrics,
                    "notes": entry.notes,
                    "approach_notes": approach.notes,
                    "rank": approach.rank,
                }

        for (paper_id, approach_name, metric_name), values in aggregate.items():
            deduped_values = []
            for value in values:
                cleaned = self._clean_value(value)
                if cleaned not in deduped_values:
                    deduped_values.append(cleaned)

            existing = (
                self.db.query(models.Metric)
                .filter_by(
                    run_id=self.run_id,
                    paper_id=paper_id,
                    approach=approach_name,
                    metric_name=metric_name,
                )
                .one_or_none()
            )
            payload = {
                "alternative_metrics": metadata[(paper_id, approach_name, metric_name)]["alternative_metrics"],
                "notes": metadata[(paper_id, approach_name, metric_name)]["notes"],
                "approach_notes": metadata[(paper_id, approach_name, metric_name)]["approach_notes"],
                "rank": metadata[(paper_id, approach_name, metric_name)]["rank"],
                "values": deduped_values,
                "paper": {
                    "id": paper_id,
                    "title": entry.title,
                    "authors": entry.authors,
                    "url": entry.url or paper_row.url,
                    "venue": paper_row.venue,
                    "year": entry.year,
                },
            }
            payload = self._clean_value(payload)

            if existing:
                existing.metric_value = " | ".join(deduped_values)
                existing.raw_data = payload
            else:
                metric_row = models.Metric(
                    run_id=self.run_id,
                    paper_id=paper_id,
                    approach=approach_name,
                    metric_name=metric_name,
                    metric_value=" | ".join(deduped_values),
                    raw_data=payload,
                )
                self.db.add(metric_row)
        if not aggregate:
            target_approaches = list(entry.approach_results)
            if not target_approaches:
                placeholder = {
                    "approach": "No approach reported",
                    "notes": "",
                    "rank": 0,
                }
                target_approaches = [placeholder]  # type: ignore[list-item]
            for approach in target_approaches:
                approach_name = getattr(approach, "approach", None)
                if approach_name is None and isinstance(approach, dict):
                    approach_name = approach.get("approach")
                if not approach_name:
                    approach_name = "No approach reported"
                approach_notes = getattr(approach, "notes", None)
                if approach_notes is None and isinstance(approach, dict):
                    approach_notes = approach.get("notes")
                approach_rank = getattr(approach, "rank", None)
                if approach_rank is None and isinstance(approach, dict):
                    approach_rank = approach.get("rank")
                payload = {
                    "alternative_metrics": entry.alternative_metrics,
                    "notes": entry.notes,
                    "approach_notes": approach_notes or "",
                    "rank": approach_rank or 0,
                    "values": [],
                    "paper": {
                        "id": entry.paper_id,
                        "title": entry.title,
                        "authors": entry.authors,
                        "url": entry.url or paper_row.url,
                        "venue": paper_row.venue,
                        "year": entry.year,
                    },
                }
                payload = self._clean_value(payload)
                existing_placeholder = (
                    self.db.query(models.Metric)
                    .filter_by(
                        run_id=self.run_id,
                        paper_id=entry.paper_id,
                        approach=approach_name,
                        metric_name=PLACEHOLDER_METRIC_NAME,
                    )
                    .one_or_none()
                )
                if existing_placeholder:
                    existing_placeholder.metric_value = ""
                    existing_placeholder.raw_data = payload
                else:
                    metric_row = models.Metric(
                        run_id=self.run_id,
                        paper_id=entry.paper_id,
                        approach=approach_name,
                        metric_name=PLACEHOLDER_METRIC_NAME,
                        metric_value="",
                        raw_data=payload,
                    )
                    self.db.add(metric_row)
        self.db.flush()

        capture_count = len(entry.approach_results)
        capture_message = f"{capture_count} approach{'es' if capture_count != 1 else ''} logged"
        self._upsert_progress(
            citation_index,
            {
                "paperId": entry.paper_id,
                "title": entry.title,
                "year": entry.year,
                "venue": paper_row.venue,
                "url": entry.url or paper_row.url,
                "authors": entry.authors,
            },
            "captured",
            capture_message,
        )

        self._emit(
            {
                "type": "entry_added",
                "index": citation_index,
                "paper_id": entry.paper_id,
                "title": entry.title,
                "year": entry.year,
                "venue": self._clean_value(paper_row.venue),
                "url": self._clean_value(entry.url or paper_row.url),
                "authors": self._clean_value(entry.authors),
                "entry_notes": entry.notes,
                "approaches": [
                    {
                        "name": approach.approach,
                        "metrics": approach.metrics,
                        "notes": approach.notes,
                        "rank": approach.rank,
                    }
                    for approach in entry.approach_results
                ],
                "alternative_metrics": entry.alternative_metrics,
                "notes": entry.notes,
                "reason": capture_message,
            }
        )

    def log_completion(
        self,
        metrics: Sequence[MetricDefinition],
        entries: Sequence[BenchmarkEntry],
        table_markdown: str,
    ) -> None:
        cleaned_markdown = self._clean_value(table_markdown) if table_markdown else table_markdown
        run = self.db.get(models.Run, self.run_id)
        if run:
            run.status = "completed"
            run.finished_at = datetime.utcnow()
            run.table_markdown = cleaned_markdown
        self._emit(
            {
                "type": "complete",
                "table_markdown": cleaned_markdown,
                "entry_count": len(entries),
                "metric_count": len(metrics),
            }
        )

    def log_failure(self, error: Exception) -> None:
        message = self._clean_value(str(error)) if error else ""
        run = self.db.get(models.Run, self.run_id)
        if run:
            run.status = "failed"
            run.error_message = message
            run.finished_at = datetime.utcnow()
        self._emit(
            {
                "type": "error",
                "message": message,
            }
        )
