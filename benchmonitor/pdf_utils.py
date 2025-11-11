"""Helpers for retrieving and parsing PDFs."""
from __future__ import annotations

import io
import logging
from typing import Optional

import requests
from pypdf import PdfReader

logger = logging.getLogger(__name__)


def extract_text_from_pdf_url(
    url: str,
    *,
    max_pages: int = 25,
    timeout: int = 30,
) -> Optional[str]:
    """Download a PDF and return a rough text extraction."""

    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("Failed to download PDF %s: %s", url, exc)
        return None

    try:
        reader = PdfReader(io.BytesIO(response.content))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to read PDF %s: %s", url, exc)
        return None

    texts: list[str] = []
    for index, page in enumerate(reader.pages):
        if index >= max_pages:
            break
        try:
            texts.append(page.extract_text() or "")
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping page %s in %s: %s", index, url, exc)
            continue
    combined = "\n".join(texts).strip()
    return combined or None
