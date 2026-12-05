"""Read-only allowlist. No filesystem, shell, URL or download tool."""

from dataclasses import dataclass

from radiology_rag.retrieval.hybrid import DOCUMENT_SYSTEMS

from .contracts import TOOLS, ToolFailure, obj, string, strings, validate


@dataclass(frozen=True)
class Tool:
    identifier: str
    description: str
    arguments: dict
    effects: str = "read_only_local_documentation"
    maximum_results: int = 4


class ToolRegistry:
    def __init__(self):
        search = obj({"query": string(1600, minLength=1),
                      "system": string(enum=list(DOCUMENT_SYSTEMS))})
        self.tools = {t.identifier: t for t in (
            Tool(TOOLS[0], "Search existing text/table indices; reformulate to find missing facts.",
                 search),
            Tool(TOOLS[1], "Locate registered figures by metadata; does NOT interpret pixels.",
                 search),
            Tool(TOOLS[2], "Inspect already retrieved evidence and document locators.",
                 obj({"evidence_ids": strings(4, 40)})),
            Tool(TOOLS[3], "List documents actually loaded, their versions and roles.", obj({})),
        )}

    def describe(self):
        return [{"identifier": t.identifier, "description": t.description,
                 "arguments": t.arguments, "result_contract": {
                     "sources": "validated local source records, max 4; may be empty",
                     "documents": "loaded document metadata only", "error": "safe error code"},
                 "effects": t.effects, "maximum_results": t.maximum_results}
                for t in self.tools.values()]

    def arguments(self, action):
        tool = self.tools.get(action["tool"])
        if not tool:
            raise ValueError("Unknown tool")
        if tool.identifier.startswith("search_"):
            if action["evidence_ids"]:
                raise ValueError("Search does not accept evidence IDs")
            args = {"query": action["query"], "system": action["system"]}
        elif tool.identifier == "inspect_evidence":
            if action["query"]:
                raise ValueError("Inspect does not accept a query")
            args = {"evidence_ids": action["evidence_ids"]}
        else:
            if action["query"] or action["evidence_ids"]:
                raise ValueError("Document listing has no arguments")
            args = {}
        return validate(args, tool.arguments)

    def execute(self, name, arguments, backend, state, remaining):
        tool = self.tools.get(name)
        if not tool:
            raise ValueError("Unknown tool")
        validate(arguments, tool.arguments)
        if name == "inspect_evidence":
            ids = arguments["evidence_ids"]
            if not ids or any(i not in state.evidence for i in ids):
                raise ValueError("Unknown evidence ID")
            return {"sources": [state.evidence[i] for i in ids], "documents": []}
        if name == "list_document_versions":
            return {"sources": [], "documents": backend.documents()}
        if state.system != "all" and arguments["system"] != state.system:
            raise ToolFailure("user_filter_expansion")
        sources = backend.search(name, **arguments, remaining=remaining)
        if not isinstance(sources, list) or len(sources) > tool.maximum_results:
            raise ValueError("Invalid tool result")
        for source in sources:
            if (not isinstance(source, dict) or not source.get("identity_verified")
                    or not source.get("document_id") or not source.get("source_sha256")
                    or not isinstance(source.get("text"), str)):
                raise ValueError("Unverified tool source")
            if arguments["system"] != "all" and source.get("system") != arguments["system"]:
                raise ValueError("Tool source lies outside the approved documentary scope")
        return {"sources": sources, "documents": []}
