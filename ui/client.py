"""HTTP client strictly communicating with the FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_API_BASE_URL = "http://localhost:8000"
DEFAULT_HEALTH_TIMEOUT_SECONDS = 5.0
DEFAULT_CHAT_TIMEOUT_SECONDS = 180.0


class APIRequestError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error status."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def get_api_base_url() -> str:
    """Resolve backend API base URL from API_BASE_URL env var or localhost default."""
    raw = os.getenv("API_BASE_URL", DEFAULT_API_BASE_URL).strip()
    return (raw or DEFAULT_API_BASE_URL).rstrip("/")


class SupportAPIClient:
    """Thin synchronous HTTP client for FastAPI /api/* endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        chat_timeout: float = DEFAULT_CHAT_TIMEOUT_SECONDS,
        health_timeout: float = DEFAULT_HEALTH_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or get_api_base_url()).rstrip("/")
        self.chat_timeout = chat_timeout
        self.health_timeout = health_timeout
        self._transport = transport

    def _client(self, timeout: float) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=self._transport,
        )

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("detail"):
                return str(payload["detail"])
        except ValueError:
            pass
        text = response.text.strip()
        return text[:300] if text else f"HTTP {response.status_code}"

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            with self._client(timeout) as client:
                response = client.request(
                    method,
                    path,
                    headers=headers,
                    json=json_body,
                )
        except httpx.TimeoutException as exc:
            raise APIRequestError(
                f"Request to {self.base_url}{path} timed out after {timeout:.0f}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise APIRequestError(
                f"Could not reach FastAPI backend at {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail = self._extract_error_detail(response)
            raise APIRequestError(
                f"Backend returned HTTP {response.status_code}: {detail}",
                status_code=response.status_code,
            )

        data = response.json()
        if not isinstance(data, dict):
            raise APIRequestError(f"Unexpected JSON response from {path}.")
        return data

    def get_health(self) -> dict[str, Any]:
        """Fetch GET /api/health subsystem status."""
        return self._request_json(
            "GET",
            "/api/health",
            timeout=self.health_timeout,
        )

    def list_demo_customers(self) -> list[dict[str, Any]]:
        """Fetch GET /api/demo/customers persona definitions."""
        data = self._request_json(
            "GET",
            "/api/demo/customers",
            timeout=self.health_timeout,
        )
        customers = data.get("customers", [])
        return customers if isinstance(customers, list) else []

    def send_chat(
        self,
        *,
        customer_id: str,
        session_id: str,
        message: str,
    ) -> dict[str, Any]:
        """Send POST /api/chat with X-Customer-ID authentication header."""
        return self._request_json(
            "POST",
            "/api/chat",
            timeout=self.chat_timeout,
            headers={"X-Customer-ID": customer_id},
            json_body={"session_id": session_id, "message": message},
        )

    def get_session_history(
        self,
        *,
        customer_id: str,
        session_id: str,
    ) -> dict[str, Any]:
        """Fetch GET /api/sessions/{session_id} for the authenticated customer."""
        return self._request_json(
            "GET",
            f"/api/sessions/{session_id}",
            timeout=self.health_timeout,
            headers={"X-Customer-ID": customer_id},
        )

    def get_trace(
        self,
        *,
        customer_id: str,
        trace_id: str,
    ) -> dict[str, Any]:
        """Fetch GET /api/traces/{trace_id} for the authenticated customer."""
        return self._request_json(
            "GET",
            f"/api/traces/{trace_id}",
            timeout=self.health_timeout,
            headers={"X-Customer-ID": customer_id},
        )
