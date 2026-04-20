from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from dotenv import load_dotenv

from benchmonitor.config import TrackerConfig
from benchmonitor.llm_chains import (
    BenchmarkRelevance,
    MetricDefinition,
    PaperBenchmarkAnalysis,
)
from benchmonitor.openai_responses import OpenAIResponsesClient
from benchmonitor.reporting import NullReporter
from benchmonitor.tracker import BenchmarkTracker


# Load repo-level credentials so integration tests behave consistently under pytest.
load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env", override=False)


class StubSemanticScholarClient:
    def __init__(self, search_result: dict, citations: list[dict]):
        self._search_result = search_result
        self._citations = citations

    def search_papers(self, *_args, **_kwargs):
        return [self._search_result]

    def iter_citations(self, *_args, **_kwargs):
        for item in self._citations:
            yield item


@dataclass
class StubLLM:
    outputs: list[str]
    last_messages: list | None = None

    def invoke(self, messages):
        if not self.outputs:
            raise AssertionError("No more stubbed outputs available.")
        self.last_messages = messages
        return type("AIMessage", (), {"content": self.outputs.pop(0)})

class RecordingOpenAIResponsesClient(OpenAIResponsesClient):
    def __init__(self, *, model: str, **kwargs) -> None:
        super().__init__(model=model, **kwargs)
        self.calls: list[tuple[list[dict], type | None]] = []

    def run(self, input_messages: list[dict], *, pydantic_type: type | None = None):
        # Store a shallow copy so assertions can inspect the payload.
        self.calls.append(([dict(msg) for msg in input_messages], pydantic_type))
        return super().run(input_messages, pydantic_type=pydantic_type)


def test_prepare_context_uses_pdf_uploader():
    tracker = BenchmarkTracker(
        llm=StubLLM([]),
        config=TrackerConfig(semantic_scholar_api_key="test-key"),
        client=StubSemanticScholarClient(search_result={}, citations=[]),
        reporter=NullReporter(),
    )

    text, attachments = tracker._prepare_context(
        {
            "openAccessPdf": {"url": "http://example.com/hybridqa.pdf"},
            "abstract": "",
        }
    )
    assert text == "See attached PDF."
    assert attachments == ["http://example.com/hybridqa.pdf"]


def test_build_markdown_table_without_entries():
    metrics = [
        MetricDefinition(name="Accuracy", description="desc", formula=None),
    ]
    table = BenchmarkTracker._build_markdown_table(metrics, [])
    assert "No citing papers" in table


@pytest.mark.integration
def test_pdf_attachment_added_for_hybridqa_live():
    if os.getenv("RUN_LIVE_OPENAI_TEST") != "1":
        pytest.skip("Set RUN_LIVE_OPENAI_TEST=1 to run the live OpenAI HybridQA test.")

    if not os.getenv("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY must be set for the live test.")
    if not os.getenv("SEMANTIC_SCHOLAR_API_KEY"):
        pytest.skip("SEMANTIC_SCHOLAR_API_KEY must be set for the live test.")

    config = TrackerConfig.from_env(env=dict(os.environ))
    config.use_openai_responses = True
    model_name = os.getenv(
        "BENCHMONITOR_TEST_MODEL",
        config.llm_model or os.getenv("BENCHMONITOR_LLM_MODEL", "gpt-4o-mini"),
    )
    responses_client = RecordingOpenAIResponsesClient(model=model_name)
    tracker = BenchmarkTracker(
        responses_client=responses_client,
        config=config,
        reporter=NullReporter(),
    )

    original_candidates = tracker.search_benchmark_candidates("HybridQA", limit=1)
    if not original_candidates:
        pytest.skip("Semantic Scholar returned no results for HybridQA.")
    original_paper = original_candidates[0]
    metrics = tracker._extract_metrics("HybridQA", original_paper)
    metric_lookup = {metric.name.lower(): metric.name for metric in metrics}
    print("Live HybridQA metrics:", metric_lookup)
    assert metric_lookup, "Metric extraction returned no metrics."

    paper = {
        "paperId": "hybrid-graph",
        "title": "Hybrid Graphs for Table-and-Text QA using LLMs",
        "year": 2025,
        "openAccessPdf": {"url": "https://arxiv.org/pdf/2501.17767"},
        "abstract": "",
        "url": "https://arxiv.org/abs/2501.17767",
    }

    entry, reason = tracker._analyze_citation("HybridQA", metric_lookup, paper)
    assert reason == "Reported benchmark"
    assert entry is not None
    assert entry.approach_results, "Expected at least one approach with metrics"
    assert any(result.metrics for result in entry.approach_results), "Approach results missing metric values"
    assert responses_client.calls, "Expected at least one Responses API invocation."
    assert any(
        pydantic_type is BenchmarkRelevance for _, pydantic_type in responses_client.calls
    ), "Relevance screening prompt was not invoked."
    citation_calls = [
        (payload, pydantic_type)
        for payload, pydantic_type in responses_client.calls
        if pydantic_type is PaperBenchmarkAnalysis
    ]
    assert citation_calls, "Citation analysis prompt was not invoked."
    citation_payload, pydantic_type = citation_calls[-1]
    assert any(
        block.get("type") == "input_file" and block.get("file_url") == paper["openAccessPdf"]["url"]
        for message in citation_payload
        if message.get("role") == "user"
        for block in message.get("content", [])
    ), "Citation analysis payload should include the PDF attachment."
    assert pydantic_type is PaperBenchmarkAnalysis, "Responses call should use structured parsing for citations."
    print(
        "Live Hybrid Graphs for Table-and-Text QA using LLMs metrics:",
        {res.approach: res.metrics for res in entry.approach_results},
    )
    if entry.alternative_metrics:
        print(
            "Live Hybrid Graphs for Table-and-Text QA using LLMs alt metrics:",
            entry.alternative_metrics,
        )
