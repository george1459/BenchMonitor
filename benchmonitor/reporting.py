"""Progress reporting utilities for BenchMonitor."""
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

if TYPE_CHECKING:  # pragma: no cover - only for type hints
    from .llm_chains import MetricDefinition
    from .tracker import BenchmarkEntry


class TrackerReporter:
    """Base reporter interface (no-op by default)."""

    def log_start(self, benchmark_name: str) -> None:  # noqa: D401
        return None

    def log_original_paper(self, paper: dict) -> None:
        return None

    def log_benchmark_name_update(self, benchmark_name: str) -> None:
        return None

    def log_metric_schema(self, metrics: Sequence["MetricDefinition"]) -> None:
        return None

    def log_paper_lookup_start(self, benchmark_name: str, limit: int) -> None:
        return None

    def log_paper_lookup_complete(self, benchmark_name: str, count: int) -> None:
        return None

    def log_metric_extraction_start(self, paper: dict) -> None:
        return None

    def log_metric_extraction_complete(self, paper: dict, metric_count: int) -> None:
        return None

    def log_citation_total(self, count: int) -> None:
        return None

    def log_citation_fetch(self, index: int, paper: dict) -> None:
        return None

    def log_citation_skip(self, index: int, paper: dict, reason: str) -> None:
        return None

    def log_entry_added(
        self,
        citation_index: int,
        entry: "BenchmarkEntry",
        metrics: Sequence["MetricDefinition"],
        entries: Sequence["BenchmarkEntry"],
    ) -> None:
        return None

    def log_completion(
        self,
        metrics: Sequence["MetricDefinition"],
        entries: Sequence["BenchmarkEntry"],
        table_markdown: str,
    ) -> None:
        return None


class RichReporter(TrackerReporter):
    """Renders progress using Rich components."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def log_start(self, benchmark_name: str) -> None:
        self.console.rule(f"[bold cyan]Tracking {benchmark_name}")

    def log_original_paper(self, paper: dict) -> None:
        title = paper.get("title", "Unknown")
        year = paper.get("year") or "?"
        venue = paper.get("venue") or "Unknown venue"
        url = paper.get("url") or paper.get("openAccessPdf", {}).get("url")
        lines = [f"[bold]{title}[/bold] ({year})", venue]
        if url:
            lines.append(f"[blue]{url}[/blue]")
        self.console.print(Panel("\n".join(lines), title="Original Benchmark Paper"))

    def log_metric_schema(self, metrics: Sequence["MetricDefinition"]) -> None:
        table = Table(title="Benchmark Metrics", box=box.SIMPLE_HEAVY)
        table.add_column("Metric", style="bold")
        table.add_column("Description")
        table.add_column("Formula", overflow="fold")
        for metric in metrics:
            table.add_row(metric.name, metric.description, metric.formula or "-")
        self.console.print(table)

    def log_paper_lookup_start(self, benchmark_name: str, limit: int) -> None:
        self.console.print(
            f"[cyan]Searching Semantic Scholar for '{benchmark_name}' (showing up to {limit} results)...[/cyan]"
        )

    def log_paper_lookup_complete(self, benchmark_name: str, count: int) -> None:
        plural = "s" if count != 1 else ""
        self.console.print(
            f"[cyan]Semantic Scholar returned {count} candidate paper{plural} for '{benchmark_name}'.[/cyan]"
        )

    def log_metric_extraction_start(self, paper: dict) -> None:
        title = paper.get("title", "Unknown")
        self.console.print(f"[cyan]Extracting benchmark metrics from '{title}'...[/cyan]")

    def log_metric_extraction_complete(self, paper: dict, metric_count: int) -> None:
        title = paper.get("title", "Unknown")
        self.console.print(
            f"[cyan]Finished extracting {metric_count} metric{'s' if metric_count != 1 else ''} from '{title}'.[/cyan]"
        )

    def log_citation_fetch(self, index: int, paper: dict) -> None:
        title = paper.get("title", "Unnamed")
        self.console.print(f"[yellow]→[/yellow] Inspecting paper #{index}: {title}")

    def log_citation_total(self, count: int) -> None:
        self.console.print(
            f"[cyan]Scanning up to {count if count > 0 else 'all available'} citing papers[/cyan]"
        )

    def log_citation_skip(self, index: int, paper: dict, reason: str) -> None:
        title = paper.get("title", "Unnamed")
        self.console.print(
            f"[red]×[/red] Skipped paper #{index}: {title} — {reason}",
        )

    def log_entry_added(
        self,
        citation_index: int,
        entry: "BenchmarkEntry",
        metrics: Sequence["MetricDefinition"],
        entries: Sequence["BenchmarkEntry"],
    ) -> None:
        self.console.print(
            f"[green]✓[/green] Added results from [bold]{entry.title}[/bold]"
        )
        self.console.print(self._build_table(metrics, entries))

    def log_completion(
        self,
        metrics: Sequence["MetricDefinition"],
        entries: Sequence["BenchmarkEntry"],
        table_markdown: str,
    ) -> None:
        if entries:
            self.console.print(
                Panel(
                    "Final leaderboard written below. Use --max-citations to limit scan.",
                    title="Benchmark Scan Complete",
                    border_style="green",
                )
            )
            self.console.print(self._build_table(metrics, entries))
        else:
            self.console.print(
                Panel(
                    "No citing papers reported the benchmark.",
                    title="Benchmark Scan Complete",
                    border_style="yellow",
                )
            )

    def log_benchmark_name_update(self, benchmark_name: str) -> None:
        cleaned = benchmark_name or "(unknown)"
        self.console.print(f"[cyan]Detected benchmark name: [bold]{cleaned}[/bold][/cyan]")

    def _build_table(
        self,
        metrics: Sequence["MetricDefinition"],
        entries: Sequence["BenchmarkEntry"],
    ) -> Table:
        table = Table(box=box.MINIMAL_HEAVY_HEAD)
        table.add_column("Paper", style="bold", overflow="fold")
        table.add_column("Year", width=6)
        table.add_column("Approach", overflow="fold")
        for metric in metrics:
            table.add_column(metric.name, overflow="fold")
        table.add_column("Alt Metrics", overflow="fold")
        table.add_column("Notes", overflow="fold")
        for entry in entries:
            if entry.approach_results:
                first_row = True
                for approach in entry.approach_results:
                    paper_cell = entry.title if first_row else ""
                    year_cell = str(entry.year or "?") if first_row else ""
                    alt_cell = "; ".join(entry.alternative_metrics) if first_row else ""
                    notes_parts: list[str] = []
                    if approach.notes:
                        notes_parts.append(approach.notes)
                    if first_row and entry.notes:
                        notes_parts.append(entry.notes)
                    metric_cells = [
                        "; ".join(approach.metrics.get(metric.name, [])) or ""
                        for metric in metrics
                    ]
                    row = [
                        paper_cell,
                        year_cell,
                        approach.approach,
                        *metric_cells,
                        alt_cell,
                        " | ".join(notes_parts),
                    ]
                    table.add_row(*row)
                    first_row = False
            else:
                row = [
                    entry.title,
                    str(entry.year or "?"),
                    "-",
                    *["" for _ in metrics],
                    "; ".join(entry.alternative_metrics),
                    entry.notes,
                ]
                table.add_row(*row)
        return table


class NullReporter(TrackerReporter):
    """Explicit no-op reporter used as default."""

    pass
