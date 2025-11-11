from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmonitor.config import TrackerConfig
from benchmonitor.llm_chains import (
    MetricDefinition,
    MetricExtraction,
    PaperBenchmarkAnalysis,
    ReportedMetric,
)
from benchmonitor.reporting import NullReporter
from benchmonitor.tracker import BenchmarkTracker


@dataclass
class StaticMetricChain:
    response: MetricExtraction

    def invoke(self, inputs):  # noqa: D401
        return self.response


@dataclass
class StaticCitationChain:
    responses: dict[str, PaperBenchmarkAnalysis]

    def invoke(self, inputs):
        key = inputs["paper_title"]
        return self.responses[key]


class StubSemanticScholarClient:
    def __init__(self, search_result: dict, citations: list[dict]):
        self._search_result = search_result
        self._citations = citations
        self.search_queries: list[str] = []

    def search_papers(self, query: str, **_kwargs):
        self.search_queries.append(query)
        return [self._search_result]

    def iter_citations(self, *_args, **_kwargs):
        for item in self._citations:
            yield item


def test_tracker_compiles_report_from_citations():
    metric_response = MetricExtraction(
        metrics=[
            MetricDefinition(
                name="Accuracy", description="Portion of correct answers", formula=None
            ),
        ],
        confidence=0.9,
    )
    citation_responses = {
        "Paper A": PaperBenchmarkAnalysis(
            uses_benchmark=True,
            reported_metrics=[
                ReportedMetric(
                    name="Accuracy",
                    value="93.1",
                    units="%",
                    details="test set",
                ),
                ReportedMetric(name="NovelScore", value="0.7", units=None, details=None),
            ],
            alternative_metrics=["Macro-F1"],
            notes="Uses 70B params",
        ),
        "Paper B": PaperBenchmarkAnalysis(
            uses_benchmark=False,
            reported_metrics=[],
            alternative_metrics=[],
            notes="",
        ),
    }
    client = StubSemanticScholarClient(
        search_result={
            "paperId": "orig",
            "title": "My Benchmark",
            "abstract": "Defines Accuracy",
        },
        citations=[
            {"paperId": "c1", "title": "Paper A", "year": 2024, "abstract": "results", "url": "http://example.com/a"},
            {"paperId": "c2", "title": "Paper B", "year": 2023, "abstract": "no results"},
        ],
    )
    tracker = BenchmarkTracker(
        llm=None,
        config=TrackerConfig(max_citations=5),
        client=client,
        metric_chain=StaticMetricChain(metric_response),
        citation_chain=StaticCitationChain(citation_responses),
        reporter=NullReporter(),
    )

    report = tracker.analyze_benchmark("My Benchmark")

    assert report.original_paper["title"] == "My Benchmark"
    assert len(report.entries) == 1
    entry = report.entries[0]
    assert entry.title == "Paper A"
    assert entry.reported_metrics["Accuracy"] == "93.1 % (test set)"
    assert "0.7" in entry.alternative_metrics
    assert "Paper A" in report.table_markdown


def test_build_markdown_table_without_entries():
    metrics = [
        MetricDefinition(name="Accuracy", description="desc", formula=None),
    ]
    table = BenchmarkTracker._build_markdown_table(metrics, [])
    assert "No citing papers" in table
