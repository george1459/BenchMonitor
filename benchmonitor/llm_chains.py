"""LangChain prompts and schemas used by the tracker."""
from __future__ import annotations

from typing import List

from langchain.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


class MetricDefinition(BaseModel):
    name: str = Field(..., description="Metric name as introduced by the benchmark")
    description: str = Field(
        ..., description="What does the metric capture according to the paper?"
    )
    formula: str | None = Field(
        default=None, description="Optional formula or computation instructions"
    )


class MetricExtraction(BaseModel):
    metrics: List[MetricDefinition]
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model confidence in the extracted list"
    )


class ReportedMetric(BaseModel):
    name: str = Field(..., description="Metric name, preferably matching the benchmark")
    value: str = Field(..., description="Value exactly as in the paper")
    units: str | None = Field(default=None, description="Units such as %, F1, etc.")
    details: str | None = Field(
        default=None,
        description="Any qualifiers (subset, dev/test split, additional context)",
    )


class MethodResult(BaseModel):
    approach: str = Field(..., description="Name of the model/approach/baseline")
    metrics: List[ReportedMetric] = Field(
        default_factory=list,
        description="Metrics reported for this approach",
    )
    notes: str | None = Field(
        default=None,
        description="Optional notes about experimental setup or additional qualifiers",
    )


class PaperBenchmarkAnalysis(BaseModel):
    uses_benchmark: bool = Field(
        ..., description="True if the citing paper reports results on the benchmark"
    )
    method_results: List[MethodResult] = Field(
        default_factory=list,
        description="Results grouped by approach/model, including metrics for each",
    )
    alternative_metrics: List[str] = Field(
        default_factory=list,
        description="Metrics newly proposed or variants of the benchmark",
    )
    notes: str = Field(
        default="",
        description="Anything noteworthy about setup, model, or reported numbers",
    )


class BenchmarkIdentity(BaseModel):
    benchmark_name: str = Field(
        ...,
        description="Concise benchmark name as it should appear in summaries (avoid paper titles)",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence that the suggested name reflects the benchmark's common usage",
    )
    rationale: str = Field(
        default="",
        description="Brief explanation backing the chosen benchmark name",
    )


class BenchmarkRelevance(BaseModel):
    likely_reports: bool = Field(
        ...,
        description="True if the abstract suggests the paper runs experiments on the benchmark",
    )
    reason: str = Field(
        default="",
        description="Brief justification drawn from the abstract",
    )


def get_metric_prompt_parser():
    parser = PydanticOutputParser(pydantic_object=MetricExtraction)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You read NLP benchmark papers and enumerate the core evaluation metrics. "
                "Capture every metric the benchmark creators defined, even if a metric is "
                "only used on a subset of tasks. Respond using the provided JSON schema.",
            ),
            (
                "human",
                "Benchmark name: {benchmark_name}\n"
                "Paper title: {paper_title}\n"
                "Excerpt:\n{paper_text}\n\n"
                "List every metric defined by the benchmark authors (do not omit metrics "
                "that were reported for only some models or sections).",
            ),
            (
                "system",
                "JSON schema instructions: {format_instructions}",
            ),
        ]
    )
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


def get_citation_prompt_parser():
    parser = PydanticOutputParser(pydantic_object=PaperBenchmarkAnalysis)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given a paper excerpt, decide if it reports results for the provided "
                "benchmark, extract the metric values for every method/model reported "
                "(not just the best-performing one), and note any alternative metrics. "
                "Group metrics by approach so that each model/baseline has its own entry.",
            ),
            (
                "human",
                "Benchmark: {benchmark_name}\n"
                "Metrics to look for: {metric_names}\n"
                "Paper title: {paper_title}\n"
                "Excerpt:\n{paper_text}\n\n"
                "Extract every metric value the paper reports for this benchmark, covering "
                "each model/baseline/ablation mentioned (do not collapse multiple rows "
                "into a single \"best\" score). Keep metrics grouped under the approach that "
                "reported them. Include dev/test splits or similar qualifiers in the metric "
                "details field.",
            ),
            (
                "system",
                "Always answer with JSON: {format_instructions}",
            ),
        ]
    )
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


def get_relevance_prompt_parser():
    parser = PydanticOutputParser(pydantic_object=BenchmarkRelevance)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You analyze paper abstracts to decide if the paper likely reports experiments on a benchmark.",
            ),
            (
                "human",
                "Benchmark: {benchmark_name}\n"
                "Paper title: {paper_title}\n"
                "Abstract:\n{paper_abstract}\n\n"
                "Does this abstract suggest the paper runs experiments on the benchmark? "
                "Answer using the provided JSON schema, with `likely_reports` set to False when the benchmark "
                "is mentioned only in background or related work. However, if it is possible that the paper runs experiments on the benchmark, set `likely_reports` to True."
                "This could be the case if the paper mentions that it conducts experiments on many benchmarks without specifying which one."
            ),
            (
                "system",
                "Always respond in JSON: {format_instructions}",
            ),
        ]
    )
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


class RankedApproachSummary(BaseModel):
    approach: str = Field(..., description="Name of the approach/model/baseline")
    rank: int = Field(..., ge=1, description="1 for the strongest approach, increasing for lower ranks")
    notes: str = Field(
        default="",
        description="Short note summarizing key insight or caveat for this approach",
    )


class PaperApproachRanking(BaseModel):
    ranked_approaches: List[RankedApproachSummary] = Field(
        default_factory=list,
        description="Approaches ordered from best (rank 1) to worst performance",
    )


def get_ranking_prompt_parser():
    parser = PydanticOutputParser(pydantic_object=PaperApproachRanking)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an analyst who reviews benchmark result tables for a single paper. "
                "Rank the approaches from best to worst based on the reported benchmark metrics. "
                "Favor higher values unless the metric clearly indicates that lower is better. "
                "Mention any important caveats in a concise note per approach. "
                "Only rank approaches that appear in the provided summaries—do not invent new rows. "
                "When multiple approaches are variations evaluated within this paper and a baseline is simply re-reported "
                "from prior work (e.g., \"Human\" or a historical reference), ensure at least one approach actually studied in "
                "this paper receives rank 1 even if a legacy baseline achieves a higher score. "
                "Legacy baselines may be listed after the paper's own approaches, with notes explaining the comparison.",
            ),
            (
                "human",
                "Benchmark: {benchmark_name}\n"
                "Paper: {paper_title} ({paper_year})\n"
                "Metrics observed: {metric_names}\n"
                "Approach summaries:\n{approach_summaries}\n\n"
                "Return JSON describing the approaches in ranked order. Use rank=1 for the strongest "
                "approach. If two approaches tie, assign the same rank but preserve their listed order. "
                "Respond using the schema: {format_instructions}",
            ),
        ]
    )
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())
    return prompt, parser


def get_benchmark_identity_prompt_parser():
    parser = PydanticOutputParser(pydantic_object=BenchmarkIdentity)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You read benchmark papers and identify the concise benchmark name used by the community. "
                "Prefer the short name that appears in tables or is commonly cited (e.g., 'SQuAD' instead of a full paper title). "
                "If you are unsure, reuse the provided fallback name.",
            ),
            (
                "human",
                "Fallback name: {fallback_name}\n"
                "Paper title: {paper_title}\n"
                "Excerpt:\n{paper_text}\n\n"
                "Suggest the benchmark's commonly used name, keeping it under 10 words, and avoid surrounding quotes. "
                "If no better name is apparent, return the fallback name.",
            ),
            (
                "system",
                "Respond using JSON: {format_instructions}",
            ),
        ]
    )
    prompt = prompt.partial(format_instructions=parser.get_format_instructions())
    return prompt, parser
