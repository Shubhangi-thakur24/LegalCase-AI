"""Tests for Indian Kanoon API integration and automatic eCourts fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from backend.agents.case_retrieval.agent import MilaanAgent
from backend.agents.context import AgentContext
from backend.agents.enums import AgentStatus
from backend.agents.schemas import AgentInput
from backend.ecourts.errors import ECourtsRequestError
from backend.rag.agentic.query_classifier import LegalQueryIntent, QueryAnalysis, ToolType
from backend.rag.agentic.tool_router import ToolRouter
from backend.schemas.ecourts import ECourtsCaseResponse
from backend.web_research.connectors import indian_kanoon as ik_mod


class _FailingECourtsService:
    def __init__(self, host: str = "webapi.ecourtsindia.com") -> None:
        self.config = SimpleNamespace(
            enabled=True,
            api_key="test-ecourts-key",
            host=host,
            max_page_size=20,
        )

    async def search(self, *args, **kwargs):
        raise ECourtsRequestError("The eCourtsIndia provider rejected the search (status 402).")

    async def search_cases(self, *args, **kwargs):
        raise ECourtsRequestError("The eCourtsIndia provider rejected the search (status 402).")


@pytest.mark.asyncio
async def test_search_and_fetch_kanoon_api_strips_html_and_sends_token(monkeypatch):
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if request.url.path == "/search/":
            return httpx.Response(
                200,
                json={
                    "found": "12 results",
                    "docs": [
                        {
                            "tid": 1823824,
                            "title": "Section <b>138</b> Negotiable Instruments Act",
                            "headline": "Dishonour of <em>cheque</em> for insufficiency of funds.",
                            "docsource": "Central Government Act",
                            "publishdate": "1881-12-09",
                            "numcites": 0,
                            "numcitedby": 45000,
                        }
                    ],
                },
            )
        if request.url.path == "/doc/1823824/":
            return httpx.Response(
                200,
                json={
                    "tid": 1823824,
                    "title": "Section <b>138</b> NI Act",
                    "doc": "<p>Where any <b>cheque</b> drawn by a person...</p>",
                    "docsource": "Central Government Act",
                    "publishdate": "1881-12-09",
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(ik_mod, "resolve_kanoon_api_key", lambda: "kanoon-test-token")
    monkeypatch.setattr(ik_mod.httpx, "AsyncClient", client_factory)

    search_out = await ik_mod.search_kanoon_api("section 138 cheque", top_k=5)
    doc_out = await ik_mod.fetch_kanoon_doc_api("1823824")

    assert seen_headers[0]["authorization"] == "Token kanoon-test-token"
    assert search_out["docs"][0]["tid"] == "1823824"
    assert search_out["docs"][0]["title"] == "Section 138 Negotiable Instruments Act"
    assert "cheque" in search_out["docs"][0]["headline"]
    assert "<b>" not in search_out["docs"][0]["headline"]
    assert "<b>" not in doc_out["text"]
    assert "cheque" in doc_out["text"]
    assert "drawn by a person" in doc_out["text"]


@pytest.mark.asyncio
async def test_milaan_agent_falls_back_to_kanoon_on_ecourts_failure(monkeypatch):
    monkeypatch.setenv("KANOON_API_KEY", "kanoon-test-token")
    monkeypatch.setattr(ik_mod, "resolve_kanoon_api_key", lambda: "kanoon-test-token")

    async def fake_search_kanoon(query: str, *, page: int = 0, top_k: int = 10, timeout_seconds=None):
        return {
            "found": "1",
            "docs": [
                {
                    "tid": "998877",
                    "title": "Dashrath Rupsingh Rathod vs State Of Maharashtra",
                    "headline": "Territorial jurisdiction under Section 138 NI Act.",
                    "court": "Supreme Court of India",
                    "publishdate": "2014-08-01",
                    "numcites": 18,
                    "numcitedby": 1200,
                    "url": "https://indiankanoon.org/doc/998877/",
                }
            ],
        }

    monkeypatch.setattr(ik_mod, "search_kanoon_api", fake_search_kanoon)

    agent = MilaanAgent()
    service = _FailingECourtsService(host="webapi.ecourtsindia.com")
    req = AgentInput(
        request_id="req-1",
        workflow_id="wf-1",
        query="Section 138 NI Act cheque bounce",
        authorized_context={"page_size": 5},
    )
    res = await agent.execute(req, "trace-1", AgentContext(user_id="user-1", ecourts_service=service))

    assert res.status == AgentStatus.SUCCESS
    assert res.structured_data["provider"] == "indiankanoon"
    assert res.structured_data["case_count"] == 1
    case_item = res.structured_data["cases"][0]
    validated = ECourtsCaseResponse.model_validate(case_item)
    assert validated.source_provider == "indiankanoon"
    assert validated.cnr == "IK-998877"
    assert validated.court_name == "Supreme Court of India"


@pytest.mark.asyncio
async def test_milaan_agent_skips_kanoon_fallback_for_provider_test_host(monkeypatch):
    monkeypatch.setenv("KANOON_API_KEY", "kanoon-test-token")
    agent = MilaanAgent()
    service = _FailingECourtsService(host="provider.test")
    req = AgentInput(
        request_id="req-2",
        workflow_id="wf-2",
        query="Section 138 NI Act",
        authorized_context={},
    )
    res = await agent.execute(req, "trace-2", AgentContext(user_id="user-1", ecourts_service=service))
    assert res.status == AgentStatus.FAILED


@pytest.mark.asyncio
async def test_tool_router_ecourts_falls_back_to_kanoon_with_full_doc_text(monkeypatch):
    monkeypatch.setattr(ik_mod, "resolve_kanoon_api_key", lambda: "kanoon-test-token")
    router = ToolRouter(
        retriever=None,
        ecourts_client=_FailingECourtsService(host="webapi.ecourtsindia.com"),
    )

    async def fake_search_kanoon(query: str, *, page: int = 0, top_k: int = 10, timeout_seconds=None):
        return {
            "found": "1",
            "docs": [
                {
                    "tid": "554433",
                    "title": "Arnesh Kumar vs State Of Bihar",
                    "headline": "Guidelines for arrest under Section 41 CrPC.",
                    "court": "Supreme Court of India",
                    "publishdate": "2014-07-02",
                    "url": "https://indiankanoon.org/doc/554433/",
                }
            ],
        }

    async def fake_fetch_doc(doc_id: str, *, timeout_seconds=None):
        return {
            "tid": doc_id,
            "title": "Arnesh Kumar vs State Of Bihar",
            "text": "Police officers shall not automatically arrest when a case under Section 498A IPC is registered.",
            "court": "Supreme Court of India",
            "publishdate": "2014-07-02",
            "url": f"https://indiankanoon.org/doc/{doc_id}/",
        }

    monkeypatch.setattr(ik_mod, "search_kanoon_api", fake_search_kanoon)
    monkeypatch.setattr(ik_mod, "fetch_kanoon_doc_api", fake_fetch_doc)

    analysis = QueryAnalysis(
        intent=LegalQueryIntent.STRATEGY,
        language="en",
        temperature=0.2,
        max_tokens=1024,
        suggested_structure=[],
        required_tools=[ToolType.ECOURTS_API],
    )
    tool_res = await router._run_ecourts_api(query="Arnesh Kumar arrest guidelines", analysis=analysis, top_k=5)

    assert tool_res.success is True
    assert len(tool_res.data) == 1
    assert tool_res.data[0]["source"] == "indian_kanoon_api"
    assert tool_res.data[0]["source_url"] == "https://indiankanoon.org/doc/554433/"
    assert "Police officers shall not automatically arrest" in tool_res.data[0]["text"]
