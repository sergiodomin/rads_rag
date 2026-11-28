"""Observable state; no hidden chain of thought is persisted."""

import hashlib
import json
import uuid
from dataclasses import dataclass, field


def identity(source):
    fields = [source.get(k) for k in (
        "document_id", "document_version", "source_sha256", "xml_sha256",
        "chunk_id", "asset_id", "pages", "bbox")]
    fields.append(hashlib.sha256(source.get("text", "").encode()).hexdigest())
    return "E" + hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:24]


@dataclass
class AgentState:
    question: str
    system: str = "all"
    version: str = ""
    objective: str = "documentary_answer"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    evidence: dict = field(default_factory=dict)
    queries: list = field(default_factory=list)
    events: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    iterations: int = 0
    tool_calls: int = 0
    llm_calls: int = 0
    tokens: int = 0
    signatures: set = field(default_factory=set)
    status: str = "running"
    reason: str = ""
    model_assessment: str = "absent"
    requirements: list = field(default_factory=list)
    contradictions: list = field(default_factory=list)

    def accumulate(self, sources, maximum):
        new, excluded = [], []
        for source in sources:
            key = identity(source)
            if key in self.evidence:
                continue
            if len(self.evidence) >= maximum:
                excluded.append(key)
                continue
            self.evidence[key] = {**source, "evidence_id": key}
            new.append(key)
        return new, excluded

    def view(self):
        return {"question": self.question, "system": self.system, "version": self.version,
                "objective": self.objective, "queries": self.queries,
                "requirements": self.requirements, "possible_contradictions": self.contradictions,
                "consumed": {"iterations": self.iterations, "tool_calls": self.tool_calls,
                             "llm_calls": self.llm_calls, "tokens": self.tokens},
                "missing_information": self.missing,
                "evidence": [{k: s.get(k) for k in (
                    "evidence_id", "system", "document_version", "document_role", "pages",
                    "title", "text", "evidence_type", "document_id", "source_sha256",
                    "xml_sha256", "bbox", "printed_pages", "xml_element_id", "table_row")}
                    for s in self.evidence.values()],
                "observations": [{k: event[k] for k in (
                    "kind", "tool", "error", "error_hint", "error_type", "executed", "arguments",
                    "new_evidence_ids", "observed_evidence_ids",
                    "documents", "seconds")
                    if k in event} for event in self.events[-4:]]}
