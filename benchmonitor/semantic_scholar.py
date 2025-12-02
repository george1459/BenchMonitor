"""Lightweight client for the Semantic Scholar Graph API."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import time
from typing import Dict, Generator, Iterable, List, Optional

import requests

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SemanticScholarClient:
    """Typed wrapper over the Semantic Scholar REST interface."""

    api_key: str
    base_url: str = "https://api.semanticscholar.org/graph/v1"
    timeout: int = 30
    max_retries: int = 5
    retry_backoff: float = 1.5
    retry_statuses: tuple[int, ...] = (429, 500, 502, 503, 504)
    _session: requests.Session = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._session = requests.Session()
        self._session.headers.update({"x-api-key": self.api_key})

    def _request(self, method: str, path: str, **kwargs) -> dict:
        url = f"{self.base_url}{path}"
        timeout = kwargs.pop("timeout", self.timeout)
        attempt = 0
        while True:
            try:
                response = self._session.request(method, url, timeout=timeout, **kwargs)
                response.raise_for_status()
                return response.json()
            except requests.HTTPError as exc:  # pragma: no cover - network failure paths
                status = exc.response.status_code if exc.response is not None else None
                if (
                    status in self.retry_statuses
                    and attempt < self.max_retries
                ):
                    delay = self.retry_backoff * (2**attempt)
                    logger.warning(
                        "Semantic Scholar request %s %s failed with status %s. Retrying in %.1fs.",
                        method,
                        path,
                        status,
                        delay,
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                raise
            except requests.RequestException as exc:  # pragma: no cover - network failure paths
                if attempt < self.max_retries:
                    delay = self.retry_backoff * (2**attempt)
                    logger.warning(
                        "Semantic Scholar request %s %s raised %s. Retrying in %.1fs.",
                        method,
                        path,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                raise

    def search_papers(
        self,
        query: str,
        *,
        limit: int = 5,
        fields: Optional[Iterable[str]] = None,
    ) -> List[dict]:
        params = {"query": query, "limit": limit}
        if fields:
            params["fields"] = ",".join(fields)
        payload = self._request("GET", "/paper/search", params=params)
        return payload.get("data", [])

    def get_paper(self, paper_id: str, *, fields: Optional[Iterable[str]] = None) -> dict:
        params: Dict[str, str] = {}
        if fields:
            params["fields"] = ",".join(fields)
        return self._request("GET", f"/paper/{paper_id}", params=params)

    def iter_citations(
        self,
        paper_id: str,
        *,
        limit: Optional[int],
        fields: Optional[Iterable[str]] = None,
    ) -> Generator[dict, None, None]:
        remaining = limit
        offset = 0
        while remaining is None or remaining > 0:
            page_size = 100 if remaining is None else min(100, remaining)
            params: Dict[str, str | int] = {"limit": page_size, "offset": offset}
            if fields:
                params["fields"] = ",".join(fields)
            payload = self._request(
                "GET", f"/paper/{paper_id}/citations", params=params
            )
            data = payload.get("data", [])
            if not data:
                break
            for item in data:
                citing = item.get("citingPaper")
                if citing:
                    yield citing
                    if remaining is not None:
                        remaining -= 1
                        if remaining == 0:
                            break
            if len(data) < page_size:
                break
            offset += page_size


DEFAULT_PAPER_FIELDS = (
    "title",
    "year",
    "abstract",
    "authors",
    "venue",
    "publicationDate",
    "externalIds",
    "url",
    "openAccessPdf",
)
