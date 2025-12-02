"""Typer CLI that exposes the benchmark tracker."""
from __future__ import annotations

import os
import typer

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from langchain_openai import AzureChatOpenAI, ChatOpenAI

from .config import TrackerConfig
from .openai_responses import OpenAIResponsesClient
from .reporting import RichReporter
from .tracker import BenchmarkTracker

app = typer.Typer(
    add_completion=False,
    help="Track benchmarks via Semantic Scholar + LLMs",
    invoke_without_command=True,
)

load_dotenv()


def _build_llm(config: TrackerConfig):
    provider = (config.llm_provider or "openai").lower()
    temperature = float(os.environ.get("BENCHMONITOR_LLM_TEMPERATURE", "0"))
    if provider == "azure":
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        api_key = os.environ.get("AZURE_OPENAI_API_KEY")
        deployment = (
            config.llm_model
            or os.environ.get("BENCHMONITOR_LLM_MODEL")
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        )
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION")
        missing = [
            name
            for name, value in [
                ("AZURE_OPENAI_ENDPOINT", endpoint),
                ("AZURE_OPENAI_API_KEY", api_key),
                ("AZURE_OPENAI_DEPLOYMENT/BENCHMONITOR_LLM_MODEL", deployment),
                ("AZURE_OPENAI_API_VERSION", api_version),
            ]
            if not value
        ]
        if missing:
            raise typer.BadParameter(
                f"Missing Azure OpenAI configuration values: {', '.join(missing)}"
            )
        return AzureChatOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            azure_deployment=deployment,
            api_version=api_version,
            temperature=temperature,
        )
    model = config.llm_model or os.environ.get("BENCHMONITOR_LLM_MODEL") or "gpt-4o-mini"
    return ChatOpenAI(model=model, temperature=temperature)


def _run_tracker(
    benchmark: str,
    max_citations: int | None,
    model: str | None,
    provider: str | None,
    paper_id: str | None,
    paper_limit: int,
    auto_select: bool,
    use_responses: bool,
) -> None:
    config = TrackerConfig.from_env(env=dict(os.environ))
    config.max_citations = max_citations
    if model:
        config.llm_model = model
    if provider:
        config.llm_provider = provider.lower()
    config.use_openai_responses = use_responses
    llm = None
    responses_client = None
    if config.use_openai_responses:
        if (config.llm_provider or "openai").lower() == "azure":
            raise typer.BadParameter(
                "OpenAI Responses attachments currently require the standard OpenAI API. "
                "Set `--provider openai`."
            )
        responses_client = OpenAIResponsesClient(
            model=config.llm_model or os.environ.get("BENCHMONITOR_LLM_MODEL") or "gpt-4o-mini"
        )
    else:
        llm = _build_llm(config)
    console = Console()
    reporter = RichReporter(console)
    tracker = BenchmarkTracker(
        llm=llm,
        responses_client=responses_client,
        config=config,
        reporter=reporter,
    )
    original_paper = _resolve_original_paper(
        tracker,
        benchmark,
        console=console,
        paper_id=paper_id,
        paper_limit=paper_limit,
        auto_select=auto_select,
    )
    report = tracker.analyze_benchmark(benchmark, original_paper=original_paper)
    typer.echo(f"Original paper: {report.original_paper.get('title')}")
    typer.echo(report.table_markdown)


def _resolve_original_paper(
    tracker: BenchmarkTracker,
    benchmark: str,
    *,
    console: Console,
    paper_id: str | None,
    paper_limit: int,
    auto_select: bool,
) -> dict:
    per_page = max(1, paper_limit)
    if paper_id:
        try:
            paper = tracker.fetch_paper_by_id(paper_id)
        except Exception as exc:  # noqa: BLE001
            raise typer.BadParameter(
                f"Unable to fetch paperId '{paper_id}': {exc}"
            ) from exc
        return paper

    tracker.reporter.log_paper_lookup_start(benchmark, per_page)
    candidates = tracker.search_benchmark_candidates(
        benchmark, limit=per_page
    )
    tracker.reporter.log_paper_lookup_complete(benchmark, len(candidates))
    if not candidates:
        raise typer.BadParameter(
            f"No Semantic Scholar results for '{benchmark}'."
        )
    if auto_select:
        console.print(
            f"[green]Auto-selecting[/green] Semantic Scholar result #1: {candidates[0].get('title')}"
        )
        return candidates[0]

    return _prompt_for_paper(
        tracker,
        benchmark,
        candidates,
        per_page,
        console,
    )


def _prompt_for_paper(
    tracker: BenchmarkTracker,
    benchmark: str,
    candidates: list[dict],
    per_page: int,
    console: Console,
) -> dict:
    current_limit = per_page
    while True:
        _render_candidates_table(candidates, console)
        console.print(
            "Press [enter] to accept candidate #1, type a number to pick a specific paper, "
            "or type 'm' to fetch more results."
        )
        response = console.input("Selection [1]: ").strip().lower()
        if response in {"", "1", "y", "yes"}:
            return candidates[0]
        if response in {"m", "more"}:
            current_limit += per_page
            tracker.reporter.log_paper_lookup_start(benchmark, current_limit)
            candidates = tracker.search_benchmark_candidates(
                benchmark, limit=current_limit
            )
            tracker.reporter.log_paper_lookup_complete(benchmark, len(candidates))
            if not candidates:
                console.print("No additional papers returned.")
            continue
        if response in {"q", "quit"}:
            raise typer.Exit(code=1)
        try:
            index = int(response)
        except ValueError:
            console.print(
                "Enter a numeric index, 'm' to see more, or 'q' to quit."
            )
            continue
        if 1 <= index <= len(candidates):
            return candidates[index - 1]
        console.print(f"Select a number between 1 and {len(candidates)}.")


def _render_candidates_table(candidates: list[dict], console: Console) -> None:
    table = Table(title="Benchmark Paper Candidates", show_lines=False)
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Title", style="bold")
    table.add_column("Year", justify="center")
    table.add_column("Venue")
    table.add_column("URL", overflow="fold")
    for idx, paper in enumerate(candidates, start=1):
        table.add_row(
            str(idx),
            paper.get("title", "Unknown"),
            str(paper.get("year") or "?"),
            paper.get("venue") or "-",
            paper.get("url") or "",
        )
    console.print(table)


@app.command()
def track(
    benchmark: str = typer.Argument(..., help="Benchmark name to investigate"),
    max_citations: int | None = typer.Option(
        None, help="Max citing papers to inspect (default: all available)"
    ),
    model: str | None = typer.Option(
        None, "--model", help="Override the chat model, e.g. gpt-4o-mini"
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="LLM provider to use (openai or azure). Overrides BENCHMONITOR_LLM_PROVIDER.",
    ),
    paper_id: str | None = typer.Option(
        None, "--paper-id", help="Semantic Scholar paperId to pin as the benchmark"
    ),
    paper_limit: int = typer.Option(
        10,
        "--paper-limit",
        help="How many candidate papers to display per page during selection",
    ),
    auto_select: bool = typer.Option(
        False,
        "--auto-select",
        help="Skip the interactive prompt and pick the top Semantic Scholar result",
    ),
    use_responses: bool = typer.Option(
        False,
        "--use-responses/--no-use-responses",
        help="Use the OpenAI Responses API with PDF attachments (OpenAI provider only)",
    ),
):
    _run_tracker(
        benchmark,
        max_citations,
        model,
        provider.lower() if provider else None,
        paper_id,
        paper_limit,
        auto_select,
        use_responses,
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    max_citations: int | None = typer.Option(
        None, help="Max citing papers to inspect (default: all available)"
    ),
    model: str | None = typer.Option(
        None, "--model", help="Override the chat model, e.g. gpt-4o-mini"
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="LLM provider to use (openai or azure). Overrides BENCHMONITOR_LLM_PROVIDER.",
    ),
    paper_id: str | None = typer.Option(
        None, "--paper-id", help="Semantic Scholar paperId to pin as the benchmark"
    ),
    paper_limit: int = typer.Option(
        10,
        "--paper-limit",
        help="How many candidate papers to display per page during selection",
    ),
    auto_select: bool = typer.Option(
        False,
        "--auto-select",
        help="Skip the interactive prompt and pick the top Semantic Scholar result",
    ),
    use_responses: bool = typer.Option(
        False,
        "--use-responses/--no-use-responses",
        help="Use the OpenAI Responses API with PDF attachments (OpenAI provider only)",
    ),
) -> None:
    if ctx.invoked_subcommand:
        return
    args = list(ctx.args)
    if not args:
        typer.echo(ctx.get_help())
        raise typer.Exit(code=1)
    benchmark, *extra = args
    if extra:
        raise typer.BadParameter(
            f"Unexpected extra arguments: {' '.join(extra)}", ctx=ctx
        )
    _run_tracker(
        benchmark,
        max_citations,
        model,
        provider.lower() if provider else None,
        paper_id,
        paper_limit,
        auto_select,
        use_responses,
    )


if __name__ == "__main__":
    app()
