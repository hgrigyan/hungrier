from __future__ import annotations

from typing import Any

import httpx
from ollama import Client as OllamaClient
from ollama import ResponseError


class OllamaUnavailableError(RuntimeError):
    pass


class OllamaModelError(RuntimeError):
    pass


class OllamaParseError(RuntimeError):
    pass


class OllamaGateway:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        timeout_seconds: int = 90,
        client: Any | None = None,
    ) -> None:
        self.host = host.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._client = client or OllamaClient(host=self.host, timeout=timeout_seconds)

    def health_check(self) -> bool:
        try:
            if hasattr(self._client, "list"):
                self._client.list()
                return True
            response = httpx.get(f"{self.host}/api/tags", timeout=3.0)
            return response.status_code == 200
        except Exception:
            return False

    def chat_structured(
        self,
        model: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        think: bool = False,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        num_predict: int = 600,
    ) -> str:
        try:
            response = self._client.chat(
                model=model,
                messages=messages,
                format=json_schema,
                think=think,
                options={
                    "temperature": temperature,
                    "num_ctx": num_ctx,
                    "num_predict": num_predict,
                },
            )
            return (
                response.message.content
                if hasattr(response, "message")
                else response["message"]["content"]
            )
        except ResponseError as exc:
            status = getattr(exc, "status_code", None)
            if status is not None and 400 <= int(status) < 500:
                raise OllamaModelError(f"Ollama model error ({status}): {exc}") from exc
            raise OllamaUnavailableError(f"Ollama server error: {exc}") from exc
        except Exception as exc:
            raise OllamaUnavailableError(f"Ollama request failed: {exc}") from exc
