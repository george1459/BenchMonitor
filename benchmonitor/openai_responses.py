"""Helpers for invoking the OpenAI Responses API."""
from __future__ import annotations

from typing import List, Optional, Type

from openai import OpenAI
from pydantic import BaseModel


class OpenAIResponsesClient:
    def __init__(
        self,
        *,
        model: str,
        max_output_tokens: int | None = None,
        reasoning_effort: str | None = "minimal",
    ) -> None:
        self.client = OpenAI()
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort

    def run(
        self,
        input_messages: List[dict],
        *,
        pydantic_type: Optional[Type[BaseModel]] = None,
    ):
        request_kwargs = {}
        if self.max_output_tokens is not None:
            request_kwargs["max_output_tokens"] = self.max_output_tokens
        if self.reasoning_effort:
            request_kwargs["reasoning"] = {"effort": self.reasoning_effort}

        if pydantic_type is not None:
            response = self.client.responses.parse(
                model=self.model,
                input=input_messages,
                text_format=pydantic_type,
                **request_kwargs,
            )
            parsed = getattr(response, "output_parsed", None)
            if parsed is not None:
                return parsed
            return self._extract_text(response)

        response = self.client.responses.create(
            model=self.model,
            input=input_messages,
            **request_kwargs,
        )
        return self._extract_text(response)

    @staticmethod
    def _extract_text(response) -> str:
        # Prefer the convenience attribute exposed by the SDK when available.
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()

        texts: List[str] = []
        output_items = getattr(response, "output", None) or []
        for item in output_items:
            item_type = getattr(item, "type", None) or (isinstance(item, dict) and item.get("type"))
            if item_type != "message":
                continue

            contents = getattr(item, "content", None)
            if contents is None and isinstance(item, dict):
                contents = item.get("content")

            for content in contents or []:
                content_type = getattr(content, "type", None)
                if content_type is None and isinstance(content, dict):
                    content_type = content.get("type")

                if content_type in {"text", "output_text"}:
                    text_value = getattr(content, "text", None)
                    if text_value is None and isinstance(content, dict):
                        text_value = content.get("text")
                    if text_value:
                        texts.append(str(text_value))
        return "\n".join(texts).strip()
