"""Synthetic, CPU-only teaching fixture. Scripted decisions are NOT a real LLM."""

import json
from contextlib import contextmanager
from copy import deepcopy


def action(tool="none", query="", *, kind="tool", missing=None, assessment="partial",
           evidence_ids=None):
    return {"action": kind, "tool": tool, "query": query, "system": "all",
            "evidence_ids": evidence_ids or [], "reason": "Synthetic documentary example",
            "missing_information": missing or [], "evidence_assessment": assessment,
            "requirements": [], "possible_contradictions": []}


def synthetic_source(key, text="Synthetic documentary evidence"):
    return {"chunk_id": key, "parent_chunk_id": key, "document_id": "synthetic",
            "document": "Synthetic guide", "source_sha256": "a" * 64,
            "xml_sha256": None, "system": "PI-RADS", "document_version": "synthetic-v1",
            "document_role": "synthetic_fixture", "pages": [1], "printed_pages": ["1"],
            "sections": [], "text": text, "evidence_type": "text",
            "identity_verified": True}


class ScriptedBackend:
    """Deterministic double for the provider boundary, with observable calls."""
    def __init__(self, decisions=None, batches=None):
        self.decisions = iter(decisions if decisions is not None else [
            action("search_guideline_text", "first requirement", missing=["second requirement"]),
            action("search_guideline_text", "second requirement", missing=["second requirement"]),
            action(kind="answer", assessment="sufficient"),
        ])
        self.batches = iter(batches if batches is not None else [
            [synthetic_source("one", "Synthetic first requirement")],
            [synthetic_source("two", "Synthetic second requirement")],
        ])
        self.calls, self.saved, self.released = [], None, False

    @contextmanager
    def session(self):
        try:
            yield
        finally:
            self.released = True

    def documents(self):
        return [{"document_id": "synthetic", "version": "synthetic-v1"}]

    def estimate(self, view, limits, *, final=False):
        return 100

    def decide(self, view, tools, limits, remaining):
        self.calls.append(("decide", deepcopy(view)))
        value = next(self.decisions)
        if isinstance(value, dict) and value["action"] == "answer" and not value["requirements"]:
            value = {**value, "requirements": [{
                "requirement": "Synthetic requirements", "status": "covered",
                "evidence_ids": [s["evidence_id"] for s in view["evidence"]][:4],
            }]}
        return (value if isinstance(value, str) else json.dumps(value),
                {"model": "scripted-fixture", "prompt_tokens": 20, "completion_tokens": 10})

    def search(self, tool, query, system, remaining):
        self.calls.append((tool, query))
        return next(self.batches)

    def complete(self, state, limits, remaining):
        self.calls.append(("complete", list(state.evidence)))
        sources = [{**s, "id": f"S{i}"} for i, s in enumerate(state.evidence.values(), 1)]
        return {"answer": "Synthetic answer backed by both requirements. [S1] [S2]",
                "sources": sources, "cited_sources": [s["id"] for s in sources],
                "abstained": False, "abstention_reason": None}, {
                    "model": "scripted-fixture", "prompt_tokens": 30, "completion_tokens": 10}

    def persist(self, result):
        self.saved = deepcopy(result)
