"""Explicit common-model arms; historical textual conditions are never renamed."""

import subprocess
from dataclasses import replace

from radiology_rag.agents.contracts import Limits
from radiology_rag.agents.local import AgentService
from radiology_rag.fusion import FusedRAG
from radiology_rag.generation.vision import VisualRAG
from radiology_rag.ingestion.catalog import sha256_file

ARMS = {
    "common_no_context": "B0", "common_reference_context": "B1",
    "common_text": "B2", "common_multimodal": "B3",
    "agentic_text": "B4-text", "agentic_multimodal": "B4-multimodal",
}


def snapshot_provenance(root):
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL
                                           ).decode().strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain")
    code = [*sorted((root / "src/radiology_rag/agents").glob("*.py"))]
    code += [p for name in ("fusion.py", "routing.py", "generation/vision.py",
                            "evaluation/agentic.py", "evaluation/agent_dataset.py", "web/server.py")
             if (p := root / "src/radiology_rag" / name).exists()]
    return {"git_revision": git("rev-parse", "HEAD"),
            "working_tree_dirty": None if status is None else bool(status),
            "code_sha256": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p)
                            for p in code},
            "profile_sha256": {str(p.relative_to(root)).replace("\\", "/"): sha256_file(p)
                               for p in sorted((root / "data/catalog").glob("*.json"))},
            "historical_drift": "Compare hashes with historical snapshots; never relabel them"}


def evaluate_common(lab, case, condition, config, reference):
    """Runs under the existing lab lock; no thread or nested resource acquisition."""
    from radiology_rag.evaluation.lab import NO_CONTEXT_PROMPT, retrieval_assessment
    engine = lab.engine
    payload = {"message": case["question"], "system": case["system"], "history": [],
               "encoder": config["encoder"], "collection": config["collection"],
               "reranker": config.get("reranker", "none"), "retriever": config["retriever"],
               "modality": "text" if condition.endswith("text") else "auto"}
    limits = Limits.from_dict(config.get("agent_limits", {}))
    strategy = config.get("comparison_strategy", "architecture_specific")
    if strategy == "architecture_specific" and not condition.startswith("agentic_"):
        limits = replace(limits, llm_calls=1, total_tokens=limits.context_tokens,
                         retrieval_rounds=1)
    if condition.startswith("agentic_"):
        payload["agent_limits"] = limits.__dict__
        result = AgentService(engine).respond(payload, already_locked=True,
                                              cancelled=lab._cancel.is_set)
    else:
        visual = VisualRAG(engine)
        spec = visual.spec()
        rag = FusedRAG(engine, visual)
        if condition == "common_no_context":
            messages = [{"role": "system", "content": NO_CONTEXT_PROMPT},
                        {"role": "user", "content": case["question"]}]
            budget = visual.budget(spec, messages, False)
            if budget["budgeted_total_tokens"] > limits.total_tokens:
                raise ValueError("Common control token budget exhausted")
            generated = visual.generate(spec, messages,
                                        timeout_seconds=limits.seconds / 4)
            result = {"answer": generated.content, "raw_answer": generated.content,
                      "sources": [], "cited_sources": [], "abstained": None,
                      "abstention_reason": "prior_knowledge_control",
                      "metrics": {**generated.metrics(), **budget, "llm_calls": 1},
                      "trace": {"messages": messages}}
        elif condition == "common_reference_context":
            result = rag.generate_sources(case["question"], [], [
                {**s, "evidence_type": "text"} for s in reference],
                {"normalized_question": case["question"]},
                {"reason": "draft_reference_context"}, timeout_seconds=limits.seconds / 4,
                total_token_limit=limits.total_tokens)
        else:
            # No changes to the heuristic routing or retrieval used by the common chat.
            from radiology_rag.routing import UnifiedChat
            plan = UnifiedChat(engine, visual).plan(payload)
            if plan["modality"] == "clarification":
                result = {"answer": plan["detail"], "sources": [], "cited_sources": [],
                          "abstained": True, "abstention_reason": plan["reason"],
                          "metrics": {"llm_calls": 0}, "trace": {"plan": plan}}
            else:
                result = rag.respond(payload, plan, already_locked=True, resource_limits=limits,
                                     retrieval_method=config["retriever"])
        result["metrics"].setdefault("llm_calls", 1)
        result["metrics"].setdefault("tool_calls", 0)
    used = result.get("sources", [])
    rounds = []
    for event in result.get("tools_executed", []):
        if (event.get("tool", "").startswith("search_")
                and event.get("new_evidence_ids") is not None):
            ids = event.get("evidence_ids", [])
            sources = [s for s in result.get("evidence", []) if s["evidence_id"] in ids]
            rounds.append({"iteration": event["iteration"],
                           "new_evidence_count": len(event["new_evidence_ids"]),
                           "retrieval": retrieval_assessment(case, sources)})
    cited = set(result.get("cited_sources", []))
    assessment = retrieval_assessment(case, used)
    historical_visual_control = (case["type"] == "image_unavailable"
                                 and condition in {"common_multimodal", "agentic_multimodal"})
    return {**result, "context_sources": used,
            "architecture": ARMS[condition],
            "experiment_modality": ("multimodal" if condition in {
                "common_multimodal", "agentic_multimodal"} else "text"),
            "comparison_strategy": config.get("comparison_strategy", "architecture_specific"),
            "resource_caps": limits.__dict__,
            "generation_attempted": result["metrics"].get("llm_calls", 0) > 0,
            "generation_executed": result["metrics"].get("llm_calls", 0) > 0,
            "automatic": {"retrieval": assessment, "per_iteration": rounds,
                "cited_evidence": retrieval_assessment(case, [s for s in used if s["id"] in cited]),
                "retrieval_precision": None,  # Positive-only draft annotations are incomplete.
                "requirement_coverage": result.get("sufficiency", {}).get("requirements"),
                "citation_ids_valid": (bool(cited) and cited <= {s["id"] for s in used}
                                       if condition != "common_no_context" else None),
                "citation_semantic_support": None,
                "abstention_appropriate_proxy": bool(result.get("abstained"))
                    if (not case["answerable"] and not historical_visual_control
                        and condition != "common_no_context") else None,
                "unnecessary_abstention_proxy": bool(result.get("abstained"))
                    if case["answerable"] else None,
                "annotation_basis": "draft_documentary_reference_not_clinical_validation"}}
