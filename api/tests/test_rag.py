"""Tests for app.rag. Run inside the api image: `pytest -q -s tests/test_rag.py`.

Scores are printed (-s) so a relevance threshold can be chosen.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make `app` importable via plain `pytest`

from app import rag  # noqa: E402
from app.config import settings  # noqa: E402

POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(settings, "chroma_dir", str(tmp_path_factory.mktemp("chroma")))
    mp.setattr(settings, "policies_dir", str(POLICIES_DIR))
    first = rag.ingest_if_empty()
    second = rag.ingest_if_empty()
    yield first, second
    mp.undo()


def _show(query, hits):
    print(f"\n[{query!r}]")
    for h in hits:
        print(f"  {h['score']:.4f}  {h['source']:<32} {h['section']}")


def test_chunking_sections():
    text = (POLICIES_DIR / "expense_policy.md").read_text(encoding="utf-8")
    chunks = rag.chunk_markdown(text, "expense_policy.md")
    assert chunks
    assert all(c["id"].startswith("expense_policy.md::") for c in chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)
    assert all(c["section"].startswith("Expense Policy") for c in chunks)
    assert any(c["section"].endswith("> Client Dinners") for c in chunks)
    assert all(len(c["text"]) < 1100 for c in chunks)


def test_ingest_idempotent(ingested):
    first, second = ingested
    print(f"\ningested chunks: {first}")
    assert first > 0
    assert second == 0


def test_client_dinner(ingested):
    hits = rag.search_policies("client dinner expense limit")
    _show("client dinner expense limit", hits)
    assert hits[0]["source"] == "expense_policy.md"
    assert "$75" in hits[0]["text"]
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    assert set(hits[0]) == {"text", "source", "section", "score"}


def test_vpn_reset(ingested):
    hits = rag.search_policies("reset VPN password")
    _show("reset VPN password", hits)
    assert hits[0]["source"] in {"devices_and_vpn_policy.md", "password_and_security_policy.md"}
    assert "reset.acme-corp.example" in hits[0]["text"]


def test_remote_days(ingested):
    hits = rag.search_policies("remote work days per week")
    _show("remote work days per week", hits)
    assert hits[0]["source"] == "remote_work_policy.md"


def test_annual_leave(ingested):
    hits = rag.search_policies("how many days of annual leave do I get")
    _show("how many days of annual leave do I get", hits)
    assert hits[0]["source"] == "leave_policy.md"


def test_out_of_domain_scores_lower(ingested):
    in_domain = [
        rag.search_policies(q, k=1)[0]["score"]
        for q in ("client dinner expense limit", "reset VPN password", "remote work days per week")
    ]
    ood = {}
    for q in ("sabbatical policy for employees on Mars", "what is the capital of France",
              "recipe for chocolate cake", "sabbatical policy"):
        hits = rag.search_policies(q)
        _show(q, hits)
        ood[q] = hits[0]["score"]
    print(f"\nin-domain top scores: {in_domain}\nout-of-domain top scores: {ood}")
    mars = ood["sabbatical policy for employees on Mars"]
    assert mars < min(in_domain) - 0.05


def test_empty_query(ingested):
    assert rag.search_policies("") == []
