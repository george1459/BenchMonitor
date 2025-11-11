"""LangChain prompts and schemas used by the tracker."""
from __future__ import annotations

from typing import List

from langchain.output_parsers import PydanticOutputParser
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSerializable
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


class PaperBenchmarkAnalysis(BaseModel):
    uses_benchmark: bool = Field(
        ..., description="True if the citing paper reports results on the benchmark"
    )
    reported_metrics: List[ReportedMetric]
    alternative_metrics: List[str] = Field(
        default_factory=list,
        description="Metrics newly proposed or variants of the benchmark",
    )
    notes: str = Field(
        default="",
        description="Anything noteworthy about setup, model, or reported numbers",
    )


def build_metric_chain(llm: BaseChatModel) -> RunnableSerializable:
    parser = PydanticOutputParser(pydantic_object=MetricExtraction)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You read NLP benchmark papers and enumerate the core evaluation metrics. "
                "Respond using the provided JSON schema.",
            ),
            (
                "human",
                "Benchmark name: {benchmark_name}\n"
                "Paper title: {paper_title}\n"
                "Excerpt:\n{paper_text}\n\n"
                "List every metric defined by the benchmark authors.",
            ),
            (
                "system",
                "JSON schema instructions: {format_instructions}",
            ),
        ]
    )
    return prompt.partial(format_instructions=parser.get_format_instructions()) | llm | parser


def build_citation_chain(llm: BaseChatModel) -> RunnableSerializable:
    parser = PydanticOutputParser(pydantic_object=PaperBenchmarkAnalysis)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Given a paper excerpt, decide if it reports results for the provided "
                "benchmark, extract the metric values, and note any alternative metrics.",
            ),
            (
                "human",
                "Benchmark: {benchmark_name}\n"
                "Metrics to look for: {metric_names}\n"
                "Paper title: {paper_title}\n"
                "Excerpt:\n{paper_text}",
            ),
            (
                "system",
                "Always answer with JSON: {format_instructions}",
            ),
        ]
    )
    return prompt.partial(format_instructions=parser.get_format_instructions()) | llm | parser
