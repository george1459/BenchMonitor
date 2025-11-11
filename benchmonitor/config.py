"""Configuration helpers for BenchMonitor."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class TrackerConfig:
    """Runtime knobs for the benchmark tracker."""

    semantic_scholar_api_key: str = ""
    max_citations: Optional[int] = None
    pdf_max_pages: int = 24
    pdf_char_limit: int = 20000
    request_timeout: int = 30
    llm_model: Optional[str] = None
    llm_provider: str = "openai"
    citation_workers: int = 3

    @classmethod
    def from_env(
        cls,
        *,
        env: Optional[dict[str, str]] = None,
    ) -> "TrackerConfig":
        env = env or {}
        api_key = env.get("SEMANTIC_SCHOLAR_API_KEY")
        if not api_key:
            raise ValueError(
                "SEMANTIC_SCHOLAR_API_KEY must be set in the environment before running BenchMonitor."
            )
        return cls(
            semantic_scholar_api_key=api_key,
            llm_model=env.get("BENCHMONITOR_LLM_MODEL"),
            llm_provider=env.get("BENCHMONITOR_LLM_PROVIDER", "openai"),
            citation_workers=int(env.get("BENCHMONITOR_CITATION_WORKERS", "3")),
        )
