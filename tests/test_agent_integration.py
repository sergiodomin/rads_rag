import json
import threading
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
import test_lab
from test_lab import config

import radiology_rag.agents.local as local
import radiology_rag.evaluation.agentic as evaluation
import radiology_rag.web.server as server_module
from radiology_rag.agents import AgentRunner
from radiology_rag.agents.examples import ScriptedBackend, synthetic_source
from radiology_rag.agents.examples import action as decision
from radiology_rag.chat import BusyError
from radiology_rag.config import Settings
from radiology_rag.evaluation.agent_dataset import development_dataset
from radiology_rag.evaluation.lab_dataset import atomic_json, load_dataset
from radiology_rag.ingestion.catalog import sha256_file

experiment = test_lab.lab


@pytest.fixture
def backend(tmp_path, monkeypatch):
    pdf = tmp_path / "manual.pdf"
    pdf.write_bytes(b"synthetic registered source")
    source = {**synthetic_source("one"), "source_sha256": sha256_file(pdf)}
    calls = []
    engine = SimpleNamespace(
        root=tmp_path, settings=Settings(base_url="http://127.0.0.1:11434", model="local"),
        chat_retrieval={}, _lock=threading.Lock(), _phase="ready",
        documents={"synthetic": {"local_path": "manual.pdf", "expected_sha256": sha256_file(pdf)}},
        release_encoder=lambda: calls.append("release"),
        _retrieve=lambda *a, **k: (calls.append((a, k)) or [source], {}),
    )
    monkeypatch.setattr(local.VisualRAG, "spec", lambda _: {"model": "synthetic-vlm"})
    return local.LocalAgentBackend(engine, {"message": "Q", "reranker": "none"}), calls


def test_adapter_reuses_retrieval_and_verifies_live_hash(backend):
    adapter, calls = backend
    with adapter.session():
        sources = adapter.search("search_guideline_text", "Q", "all", 3)
        assert adapter.engine._lock.locked()
        assert sources[0]["identity_verified"]
    assert not adapter.engine._lock.locked()
    assert len([c for c in calls if isinstance(c, tuple)]) == 1
    (adapter.root / "manual.pdf").write_bytes(b"changed")
    with pytest.raises(ValueError), adapter.session():
        adapter.search("search_guideline_text", "Q", "all", 3)
    assert not adapter.engine._lock.locked()
    assert adapter.engine._phase == "ready"


def test_busy_and_nested_lab_lock_ownership(backend):
    adapter, _ = backend
    adapter.engine._lock.acquire()
    with pytest.raises(BusyError), adapter.session():
        pytest.fail("Cannot enter busy session")
    adapter.already_locked = True
    with adapter.session():
        pass
    assert adapter.engine._lock.locked()  # Only the lab owner releases this lock.
    adapter.engine._lock.release()


def test_agent_http_route_keeps_origin_and_existing_api_contract(backend, monkeypatch):
    adapter, _ = backend
    engine = adapter.engine
    engine.document = engine.documents["synthetic"]
    engine.respond = lambda payload, **_: {"baseline": True}
    service = SimpleNamespace(respond=lambda p: AgentRunner(ScriptedBackend()).run(p["message"]))
    monkeypatch.setattr(server_module, "AgentService", lambda _: service)
    lab = SimpleNamespace(start=lambda p: {}, cancel=lambda: {},
                          review_case=lambda p: {}, review_record=lambda p: {},
                          metadata=lambda: {}, state=lambda: {}, list_runs=lambda: [])
    http = server_module.build_server(engine, port=0, lab=lab)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        origin = f"http://127.0.0.1:{http.server_address[1]}"
        with httpx.Client(base_url=origin, timeout=10) as client:
            result = client.post("/api/agent", json={"message": "Q"})
            assert result.status_code == 200
            assert result.json()["iterations"] == 2
            assert client.post("/api/agent", json={"message": "Q"},
                               headers={"Origin": "https://untrusted.invalid"}).status_code == 403
            assert client.post("/api/agent", json={"message": "Q"},
                               headers={"Host": "untrusted.invalid"}).status_code == 421
            assert client.post("/api/search", json={"message": "Q"}).json() == {"baseline": True}
            assert client.get("/.env").status_code == 404
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


def add_common_profile(lab):
    atomic_json(lab.root / "data/catalog/vision_generator.v1.json", {
        "model": "common-vlm", "ollama_digest": "common-digest", "num_predict": 384,
        "num_ctx": 8192})


def test_lab_arms_count_all_agent_calls_and_keep_historical_names(experiment):
    lab = experiment
    add_common_profile(lab)
    data = load_dataset(lab.root)
    validated = lab._validate_config(config(conditions=["common_text", "agentic_text"],
        models=["common-vlm"], num_predict=384, retriever="bm25"), data)
    assert validated["retriever"] == "bm25"
    assert validated["agent_limits"]["llm_calls"] == 5
    assert {"product", "no_context", "retrieved_context"} <= set(lab.metadata()["conditions"])
    data["cases"].extend([{**deepcopy(data["cases"][0]), "id": key}
                          for key in ("other-1", "other-2")])
    with pytest.raises(ValueError, match="12"):
        lab._validate_config(config(conditions=["common_text", "agentic_text"],
            models=["common-vlm"], num_predict=384,
            case_ids=["unit-es", "other-1", "other-2"]), data)


def test_lab_agent_runs_under_existing_lock_and_measures_each_round(experiment, monkeypatch):
    lab = experiment
    case = load_dataset(lab.root)["cases"][0]
    result = AgentRunner(ScriptedBackend()).run(case["question"])
    calls = []
    class Service:
        def __init__(self, engine):
            assert engine is lab.engine
        def respond(self, payload, **kwargs):
            calls.append(kwargs)
            return deepcopy(result)
    monkeypatch.setattr(evaluation, "AgentService", Service)
    cfg = config(models=["unit-model"], conditions=["agentic_text"])
    record = lab._evaluate(case, "agentic_text", "unit-model", cfg, {})
    assert record["status"] == "complete", record.get("error")
    assert record["architecture"] == "B4-text"
    assert record["reference_status"] == "draft"
    assert record["automatic"]["citation_semantic_support"] is None
    assert len(record["automatic"]["per_iteration"]) == 2
    assert calls[0]["already_locked"] is True


def test_append_development_preserves_all_existing_cases_and_splits(experiment):
    data = load_dataset(experiment.root)
    original = deepcopy(data)
    template = {"existing_dev_groups": [], "new_controls": [{
        "id": "agent-ambiguous", "type": "ambiguous", "question": "Which system?",
        "reason": "Unspecified system"}]}
    new = development_dataset(data, template)
    assert data == original
    assert new["cases"][:len(data["cases"])] == data["cases"]
    assert new["cases"][-1]["split"] == "dev"
    assert new["cases"][-1]["review_status"] == "draft"
    assert development_dataset(new, template) == new
    assert json.dumps(new)  # Serializable without model state or secrets.


def test_local_service_e2e_uses_real_adapters_and_shared_final_generator(backend, monkeypatch):
    adapter, calls = backend
    engine = adapter.engine
    profile = {"model": "synthetic-vlm", "ollama_digest": "fixture", "num_ctx": 8192,
               "num_predict": 384, "max_image_edge": 1008}
    monkeypatch.setattr(local.VisualRAG, "spec", lambda _: profile)
    monkeypatch.setattr(local.VisualRAG, "budget",
                        lambda *a: {"budgeted_total_tokens": 100})
    n = [0]
    sources = []
    def retrieve(*args, **kwargs):
        source = {**synthetic_source(str(len(sources))),
                  "source_sha256": engine.documents["synthetic"]["expected_sha256"]}
        sources.append(source)
        return [source], {}
    engine._retrieve = retrieve
    def generate(self, spec, messages, *, response_format, **kwargs):
        assert not engine._lock.acquire(blocking=False)
        if "action" in response_format["properties"]:
            if n[0] < 2:
                value = decision("search_guideline_text", f"missing requirement {n[0]}")
            else:
                view = json.loads(messages[-1]["content"])["state"]
                value = decision(kind="answer", assessment="sufficient")
                value["requirements"] = [{"requirement": "both", "status": "covered",
                    "evidence_ids": [s["evidence_id"] for s in view["evidence"]]}]
            n[0] += 1
        else:
            assert "Required output language: English" in messages[0]["content"]
            value = {"answer": "Synthetic supported answer", "image_source_id": "none",
                     "text_source_ids": ["S1", "S2"], "abstain": False}
        return SimpleNamespace(content=json.dumps(value), done_reason="stop",
                               metrics=lambda: {"prompt_tokens": 20, "completion_tokens": 10})
    monkeypatch.setattr(local.VisualRAG, "generate", generate)
    result = local.AgentService(engine).respond({"message": "Synthetic requirements",
        "system": "all", "reranker": "none", "collection": "structural_512",
        "answer_language": "en"})
    assert result["termination_reason"] == "answer"
    assert len(result["evidence_id_map"]) == 2
    assert result["metrics"]["llm_calls"] == 4
    assert not engine._lock.locked() and calls[-1] == "release"
    assert (engine.root / f"output/agent/runs/{result['run_id']}.json").exists()
