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
        self._owns_client = client is None
        self._client = client or OllamaClient(host=self.host, timeout=timeout_seconds)

    def health_check(self) -> bool:
        try:
            if not self._owns_client and hasattr(self._client, "list"):
                self._client.list()
                return True
            response = httpx.get(f"{self.host}/api/tags", timeout=3.0)
            return response.status_code == 200
        except Exception:
            return False

    def unload_model(self, model: str) -> None:
        try:
            if self._owns_client:
                httpx.post(
                    f"{self.host}/api/generate",
                    json={"model": model, "keep_alive": 0},
                    timeout=10.0,
                )
            elif hasattr(self._client, "generate"):
                self._client.generate(model=model, keep_alive=0)
        except Exception:
            pass

    def chat_structured(
        self,
        model: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        think: bool = False,
        temperature: float = 0.1,
        num_ctx: int = 4096,
        num_predict: int = 600,
        keep_alive: str | int | None = None,
    ) -> str:
        extra: dict[str, Any] = {}
        if keep_alive is not None:
            extra["keep_alive"] = keep_alive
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
                **extra,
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
