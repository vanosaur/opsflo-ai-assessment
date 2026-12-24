"""Shared test helpers. pytest loads this file automatically for every test."""

from types import SimpleNamespace

import httpx
import pytest


class FakeGroqClient:
    """Stands in for groq.Groq in tests, so no real API call is made.

    It returns the given replies in order (one per call) and remembers every
    request, so tests can check what our code sent and how often. A reply that is
    an exception is raised instead, to simulate an API failure.
    """

    def __init__(self, *replies: str | Exception, finish_reason: str = "stop"):
        self.replies = list(replies)
        self.finish_reason = finish_reason
        self.requests = []
        # Same shape as the real client: client.chat.completions.create(...)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        reply_text = self.replies[len(self.requests) - 1]
        if isinstance(reply_text, Exception):
            raise reply_text
        message = SimpleNamespace(content=reply_text)
        choice = SimpleNamespace(message=message, finish_reason=self.finish_reason)
        return SimpleNamespace(choices=[choice])


def make_api_error(error_class, status: int, code: str = "some_code"):
    """Build a real Groq error, with the same body shape the API sends."""
    body = {"error": {"message": "Something failed", "code": code}}
    response = httpx.Response(status, json=body, request=httpx.Request("POST", "https://test"))
    return error_class("Something failed", response=response, body=body)


@pytest.fixture
def make_fake_client():
    """Usage in a test: client = make_fake_client(reply1, reply2, ...)"""
    return FakeGroqClient


@pytest.fixture
def api_error():
    """Usage in a test: error = api_error(groq.RateLimitError, 429)"""
    return make_api_error
