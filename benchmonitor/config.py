"""Configuration helpers for BenchMonitor."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Iterable

import os
from dotenv import load_dotenv
@dataclass(slots=True)
class TrackerConfig:
    """Runtime knobs for the benchmark tracker."""

    semantic_scholar_api_key: str = ""
    max_citations: Optional[int] = None
    pdf_char_limit: int = 20000
    request_timeout: int = 30
    llm_model: Optional[str] = None
    llm_provider: str = "openai"
    use_openai_responses: bool = False
    citation_workers: int = 3
    admin_password: str = "admin"
    admin_username: str = "admin"
    skip_abstract_screening: bool = True

    @classmethod
    def from_env(
        cls,
        *,
        env: Optional[dict[str, str]] = None,
    ) -> "TrackerConfig":
        if env is None:
            env = dict(os.environ)

        if not env.get("SEMANTIC_SCHOLAR_API_KEY"):
            candidate_paths: Iterable[Path] = [
                Path.cwd() / ".env",
                Path(__file__).resolve().parents[2] / ".env",
            ]
            for path in candidate_paths:
                if path.exists():
                    load_dotenv(path, override=False)
            env = dict(os.environ) | env  # refreshed values while preserving explicit overrides

        api_key = env.get("SEMANTIC_SCHOLAR_API_KEY")
        if not api_key:
            raise ValueError(
                "SEMANTIC_SCHOLAR_API_KEY must be set in the environment before running BenchMonitor."
            )
        skip_flag = str(env.get("BENCHMONITOR_SKIP_ABSTRACT_SCREENING", "1")).lower()
        return cls(
            semantic_scholar_api_key=api_key,
            llm_model=env.get("BENCHMONITOR_LLM_MODEL"),
            llm_provider=env.get("BENCHMONITOR_LLM_PROVIDER", "openai"),
            use_openai_responses=env.get("BENCHMONITOR_USE_RESPONSES", "0") in ("1", "true", "True"),
            citation_workers=int(env.get("BENCHMONITOR_CITATION_WORKERS", "3")),
            admin_password=env.get("BENCHMONITOR_ADMIN_PASSWORD", "admin"),
            admin_username=env.get("BENCHMONITOR_ADMIN_USERNAME", "admin"),
            skip_abstract_screening=skip_flag not in {"0", "false", "off"},
        )
