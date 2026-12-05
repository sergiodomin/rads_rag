"""Closed JSON contracts, validated again in Python before dispatch."""

import json
import math
from dataclasses import asdict, dataclass

from radiology_rag.retrieval.hybrid import DOCUMENT_SYSTEMS

TOOLS = ("search_guideline_text", "search_visual_evidence", "inspect_evidence",
         "list_document_versions")

TOOL_ERROR_HINTS = {
    "incompatible_system_filter": (
        "La consulta y el filtro no son compatibles. Para buscar una consulta que menciona "
        "PI-RADS y BI-RADS usa system=all si el filtro del usuario lo permite; "
        "para una búsqueda por sistema reformula la consulta para mencionar sólo ese sistema."),
    "user_filter_expansion": "La herramienta no puede ampliar el filtro elegido por el usuario.",
    "document_identity_changed": "La identidad documental no coincide; revisa el índice local.",
}


class ToolFailure(ValueError):
    """Allowlisted diagnostic; never expose arbitrary exception strings to the planner."""
    def __init__(self, code):
        if code not in TOOL_ERROR_HINTS:
            raise ValueError("Unknown tool error code")
        self.code = code
        self.hint = TOOL_ERROR_HINTS[code]
        super().__init__(code)


def validate(value, schema):
    kind = schema["type"]
    matches = {"object": type(value) is dict, "array": type(value) is list,
               "string": type(value) is str, "integer": type(value) is int,
               "boolean": type(value) is bool}
    if not matches.get(kind, False):
        raise ValueError("Invalid contract type: " + kind)
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("Value outside contract enum")
    if kind == "object":
        props = schema["properties"]
        if not set(schema.get("required", [])) <= value.keys() or set(value) - props.keys():
            raise ValueError("Missing or unexpected contract fields")
        for key, item in value.items():
            validate(item, props[key])
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 20):
            raise ValueError("Array contract limit")
        for item in value:
            validate(item, schema["items"])
    elif kind == "string":
        if not schema.get("minLength", 0) <= len(value.strip()) <= schema.get("maxLength", 1600):
            raise ValueError("String contract limit")
    elif kind == "integer":
        if not schema.get("minimum", 0) <= value <= schema.get("maximum", 100):
            raise ValueError("Integer contract limit")
    return value


def obj(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def string(length=240, **extra):
    return {"type": "string", "maxLength": length, **extra}


def strings(size=6, length=160):
    return {"type": "array", "maxItems": size, "items": string(length)}


ACTION_SCHEMA = obj({
    "action": string(enum=["tool", "answer", "abstain"]),
    "tool": string(enum=[*TOOLS, "none"]),
    "query": string(1600), "system": string(enum=list(DOCUMENT_SYSTEMS)),
    "evidence_ids": strings(4, 40), "reason": string(240),
    "missing_information": strings(),
    "possible_contradictions": strings(4),
    "requirements": {"type": "array", "maxItems": 6, "items": obj({
        "requirement": string(160), "evidence_ids": strings(4, 40),
        "status": string(enum=["covered", "partial", "missing"]),
    })},
    "evidence_assessment": string(enum=["absent", "partial", "sufficient"]),
})


def parse_action(content):
    if not isinstance(content, str) or len(content) > 8000:
        raise ValueError("Invalid planner response")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result
    action = validate(json.loads(content, object_pairs_hook=pairs), ACTION_SCHEMA)
    if action["action"] != "tool" and action["tool"] != "none":
        raise ValueError("Terminal action cannot execute a tool")
    if action["action"] == "tool" and action["tool"] == "none":
        raise ValueError("Tool action needs a registered tool")
    return action


@dataclass(frozen=True)
class Limits:
    retrieval_rounds: int = 2
    tool_calls: int = 4
    llm_calls: int = 5
    context_tokens: int = 8192
    total_tokens: int = 24000
    seconds: float = 180
    evidence_items: int = 12

    def __post_init__(self):
        for key, low, high in (("retrieval_rounds", 1, 2), ("tool_calls", 1, 4),
                               ("llm_calls", 1, 6), ("context_tokens", 2048, 8192),
                               ("total_tokens", 512, 48000), ("evidence_items", 1, 16)):
            value = getattr(self, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError("Invalid agent limit: " + key)
        if (type(self.seconds) not in {int, float} or not math.isfinite(self.seconds)
                or not 1 <= self.seconds <= 300):
            raise ValueError("Invalid time budget")

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) - asdict(cls()).keys():
            raise ValueError("Unknown agent budget")
        return cls(**value)
