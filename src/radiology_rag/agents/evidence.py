"""Deterministic provenance/coverage checks, separated from model judgements."""


def assess(state):
    sources = list(state.evidence.values())
    systems = {s.get("system") for s in sources}
    versions = {}
    for source in sources:
        versions.setdefault(source.get("system"), set()).add(source.get("document_version"))
    return {
        "assessment_complete": state.reason in {"answer", "insufficient_evidence"},
        "identity_verified": bool(sources) and all(s.get("identity_verified") for s in sources),
        "available_systems": sorted(s for s in systems if s),
        "requested_version_present": (any(s.get("document_version") == state.version
                                          for s in sources) if state.version else None),
        "multiple_versions": any(len(values) > 1 for values in versions.values()),
        "secondary_source_present": any("secondary" in str(s.get("document_role", ""))
                                        for s in sources),
        "evidence_presence": "available" if sources else "absent",
        "model_sufficiency": state.model_assessment,
        "coverage_judgement": "experimental_model_assessment_not_expert_validated",
        "missing_information": list(state.missing),
        "possible_contradictions": state.contradictions,
        "contradiction_assessment": "experimental_model_judgement_not_verified",
        "requirements": state.requirements,
        "citation_semantic_support": None,
    }
