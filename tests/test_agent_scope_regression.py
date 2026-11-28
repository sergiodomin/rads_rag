import pytest
import test_agent_integration

from radiology_rag.agents import AgentRunner, Limits
from radiology_rag.agents.contracts import ToolFailure
from radiology_rag.agents.examples import ScriptedBackend, action, synthetic_source
from radiology_rag.chat import ChatEngine, RetrievalScopeError, validate_retrieval_scope

backend = test_agent_integration.backend
QUESTION = "Compara órgano y modalidades de PI-RADS y BI-RADS."


@pytest.mark.parametrize("query,system", [
    (QUESTION, "PI-RADS"), (QUESTION, "BI-RADS"),
    ("Qué describe BI-RADS", "PI-RADS"), ("Qué describe PI-RADS", "BI-RADS"),
])
def test_scope_rejection_precedes_any_encoder_or_index_access(query, system):
    engine = object.__new__(ChatEngine)
    engine._load_encoder = lambda *_: pytest.fail("Invalid arguments must never load weights")
    with pytest.raises(RetrievalScopeError):
        engine._retrieve(query, [], "qwen3-0.6b", "structural_512", system)


def test_local_adapter_rejects_scope_before_invoking_retriever(backend):
    adapter, calls = backend
    with pytest.raises(ToolFailure) as caught:
        adapter.search("search_guideline_text", QUESTION, "PI-RADS", 10)
    assert caught.value.code == "incompatible_system_filter"
    assert calls == []


def test_agent_corrects_bad_filter_without_spending_a_retrieval_round():
    wrong = {**action("search_guideline_text", QUESTION), "system": "PI-RADS"}
    corrected = action("search_guideline_text", QUESTION)
    fixture = ScriptedBackend([wrong, corrected, action(kind="answer", assessment="sufficient")],
        [[synthetic_source("pi"), {**synthetic_source("bi"), "system": "BI-RADS"}]])
    original_search = fixture.search
    def search(tool, query, system, remaining):
        try:
            validate_retrieval_scope(query, system)
        except RetrievalScopeError:
            raise ToolFailure("incompatible_system_filter") from None
        return original_search(tool, query, system, remaining)
    fixture.search = search
    result = AgentRunner(fixture, limits=Limits(retrieval_rounds=1)).run(QUESTION)
    assert not result["abstained"]
    assert result["iterations"] == 1
    assert result["queries"][0]["status"] == "rejected"
    assert result["metrics"]["invalid_actions"] == 1
    views = [value for key, value in fixture.calls if key == "decide"]
    error = views[1]["observations"][-1]
    assert error["error"] == "incompatible_system_filter"
    assert "system=all" in error["error_hint"]
    assert not error["executed"]


def test_technical_failure_is_not_presented_as_missing_documents():
    fixture = ScriptedBackend([action("search_guideline_text", "Q"), action(kind="abstain")], [])
    result = AgentRunner(fixture).run("Q")
    assert result["termination_reason"] == "tool_error"
    assert "error de herramienta" in result["answer"]
    assert not result["sufficiency"]["assessment_complete"]
    assert result["tools_executed"][0]["error_type"] == "Exception"


def test_successful_empty_search_remains_documentary_abstention():
    fixture = ScriptedBackend([action("search_guideline_text", "Q"), action(kind="abstain")], [[]])
    result = AgentRunner(fixture).run("Q")
    assert result["termination_reason"] == "insufficient_evidence"
    assert result["sufficiency"]["assessment_complete"]


def test_late_tool_error_reports_deadline_without_claiming_insufficient_documents():
    clock = [0]
    fixture = ScriptedBackend([action("search_guideline_text", "Q")])
    def fail(*args, **kwargs):
        clock[0] = 220
        raise RuntimeError("private diagnostic path must not be exposed")
    fixture.search = fail
    result = AgentRunner(fixture, clock=lambda: clock[0]).run("Q")
    assert result["termination_reason"] == "time_budget"
    assert "agotó el tiempo" in result["answer"]
    assert "private diagnostic" not in str(result)
    assert not result["sufficiency"]["assessment_complete"]
