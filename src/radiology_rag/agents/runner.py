"""LangGraph orchestration for the bounded documentary agent."""

import json
import time
from dataclasses import asdict
from typing import Required, TypedDict

from langgraph.graph import END, START, StateGraph

from radiology_rag.retrieval.hybrid import DOCUMENT_SYSTEMS

from .contracts import Limits, ToolFailure, parse_action
from .evidence import assess
from .state import AgentState
from .state import identity as evidence_identity
from .tools import ToolRegistry


class AgentGraphState(TypedDict, total=False):
    agent: Required[AgentState]
    action: dict
    next_node: str


def next_node(graph: AgentGraphState) -> str:
    return graph["next_node"]


class AgentRunner:
    def __init__(self, backend, *, limits=None, clock=time.monotonic, cancelled=lambda: False):
        self.backend, self.limits, self.clock = backend, limits or Limits(), clock
        self.registry, self.cancelled = ToolRegistry(), cancelled

    def run(self, question, *, system="all", version=""):
        if (not isinstance(question, str) or not 1 <= len(question.strip()) <= 1600
                or not isinstance(system, str) or system not in DOCUMENT_SYSTEMS
                or not isinstance(version, str) or len(version) > 80):
            raise ValueError("Invalid agent request")
        state = AgentState(question.strip(), system, version)
        self.state = state
        started = self.clock()
        result = None
        final_attempted = False
        recovery_reason = None
        self.token_metrics = {"prompt_tokens": 0, "completion_tokens": 0,
                              "tokens_estimated": False}

        def remaining():
            return self.limits.seconds - (self.clock() - started)

        def check():
            if self.cancelled():
                raise InterruptedError("cancelled")
            if remaining() <= 0:
                raise TimeoutError("time_budget")

        def call(final=False):
            nonlocal final_attempted
            check()
            if state.llm_calls >= self.limits.llm_calls:
                raise InterruptedError("llm_budget")
            view = state.view()
            view["remaining_budget"] = {
                "seconds": remaining(), "tokens": self.limits.total_tokens - state.tokens,
                "llm_calls": self.limits.llm_calls - state.llm_calls,
                "tool_calls": self.limits.tool_calls - state.tool_calls,
                "retrieval_rounds": self.limits.retrieval_rounds - state.iterations,
            }
            reserve = self.backend.estimate(view, self.limits, final=final)
            if reserve > self.limits.total_tokens - state.tokens:
                raise InterruptedError("token_budget")
            state.llm_calls += 1
            final_attempted |= final
            before = self.clock()
            try:
                value, metrics = (self.backend.complete(state, self.limits, remaining()) if final
                                  else self.backend.decide(view, self.registry.describe(),
                                                           self.limits, remaining()))
            except Exception:
                state.tokens += reserve
                self.token_metrics["tokens_estimated"] = True
                state.events.append({"kind": "llm_error",
                                     "phase": "final" if final else "selection",
                                     "reserved_tokens": reserve, "seconds": self.clock() - before})
                raise
            prompt, completion = metrics.get("prompt_tokens"), metrics.get("completion_tokens")
            known = type(prompt) is int and type(completion) is int
            consumed = prompt + completion if known else reserve
            state.tokens += consumed
            self.token_metrics["prompt_tokens"] += prompt or 0
            self.token_metrics["completion_tokens"] += completion or 0
            self.token_metrics["tokens_estimated"] |= not known
            state.events.append({"kind": "llm", "phase": "final" if final else "selection",
                                 "metrics": metrics, "reserved_tokens": reserve,
                                 "seconds": self.clock() - before})
            check()  # Late results never authorize a new operation or an answer.
            if state.tokens > self.limits.total_tokens:
                raise InterruptedError("token_budget")
            if not final and metrics.get("done_reason") in {"length", "max_tokens"}:
                raise InterruptedError("planner_output_truncated")
            return value

        graph_nodes = []

        def plan_node(graph: AgentGraphState):
            state = graph["agent"]
            action = parse_action(call())
            if any(i not in state.evidence for requirement in action["requirements"]
                   for i in requirement["evidence_ids"]):
                if not state.tool_calls and state.llm_calls + 2 <= self.limits.llm_calls:
                    # Start from the verified request, discarding the invalid model output.
                    state.events.append({"kind": "initial_search_recovery",
                                         "reason": "unknown_requirement_evidence_id"})
                    return {"action": {"tool": "search_guideline_text", "query": state.question,
                                       "system": state.system, "evidence_ids": []},
                            "next_node": "tool"}
                raise ValueError("Unknown requirement evidence ID")
            state.missing = action["missing_information"]
            state.model_assessment = action["evidence_assessment"]
            state.requirements = action["requirements"]
            state.contradictions = action["possible_contradictions"]
            state.events.append({"kind": "decision", **action})
            next_node = {"tool": "tool", "answer": "review", "abstain": "finish"}
            if action["action"] == "abstain":
                state.reason = "insufficient_evidence"
            return {"action": action, "next_node": next_node[action["action"]]}

        def review_node(graph: AgentGraphState):
            state = graph["agent"]
            assessment = assess(state)
            if (not state.evidence or not assessment["identity_verified"]
                    or state.model_assessment != "sufficient" or state.missing
                    or not state.requirements
                    or state.contradictions
                    or any(r["status"] != "covered" or not r["evidence_ids"]
                           for r in state.requirements)
                    or assessment["requested_version_present"] is False):
                if (state.evidence and state.missing
                        and state.model_assessment == "partial"
                        and state.llm_calls < self.limits.llm_calls - 1
                        and not any(e["kind"] == "answer_rejected"
                                    for e in state.events)):
                    state.events.append({"kind": "answer_rejected", "error_hint":
                        "Answer was blocked because you marked evidence partial. "
                        "Reassess the retrieved excerpts now. If a requirement is "
                        "still missing, search for it using targeted terms "
                        "or abstain."})
                    return {"next_node": "plan"}
                state.reason = "insufficient_evidence"
                return {"next_node": "finish"}
            return {"next_node": "generate"}

        def tool_node(graph: AgentGraphState):
            state = graph["agent"]
            action = graph["action"]
            try:
                args = self.registry.arguments(action)
            except ValueError:
                state.reason = "invalid_tool_arguments"
                return {"next_node": "recover"}
            canonical = {k: " ".join(v.split()).casefold() if isinstance(v, str) else v
                         for k, v in args.items()}
            signature = json.dumps([action["tool"], canonical], sort_keys=True,
                                   ensure_ascii=False).casefold()
            if signature in state.signatures:
                state.reason = "repeated_action_without_progress"
                return {"next_node": "recover"}
            search = action["tool"].startswith("search_")
            if state.tool_calls >= self.limits.tool_calls:
                state.reason = "tool_budget"
                return {"next_node": "recover"}
            if search and state.iterations >= self.limits.retrieval_rounds:
                state.reason = "retrieval_budget"
                return {"next_node": "recover"}
            check()
            state.signatures.add(signature)
            state.tool_calls += 1
            if search:
                state.iterations += 1
                state.queries.append({**args, "tool": action["tool"],
                                      "iteration": state.iterations})
            before = self.clock()
            if hasattr(self.backend, "last_metrics"):
                self.backend.last_metrics = {}
            try:
                observed = self.registry.execute(action["tool"], args, self.backend,
                                                 state, remaining())
            except TimeoutError:
                raise
            except Exception as error:
                known = isinstance(error, ToolFailure)
                rejected = known and error.code in {
                    "incompatible_system_filter", "user_filter_expansion"}
                if search and rejected:
                    # Rejected arguments did not perform a retrieval round.
                    state.iterations -= 1
                    state.queries[-1].update(iteration=None, status="rejected")
                state.events.append({
                    "kind": "tool", "tool": action["tool"], "arguments": args,
                    "iteration": None if rejected else state.iterations,
                    "executed": not rejected,
                    "error": error.code if known else "tool_failed",
                    "error_hint": error.hint if known else
                        "Falló la herramienta; suficiencia documental no evaluada.",
                    "error_type": type(error).__name__ if type(error).__name__ in {
                        "ValueError", "RuntimeError", "OSError", "FileNotFoundError",
                        "MemoryError", "ToolFailure", "KeyError", "TypeError",
                        "ImportError", "ModuleNotFoundError", "PermissionError"
                    } else "Exception",
                    "sources": [], "seconds": self.clock() - before,
                    "metrics": getattr(self.backend, "last_metrics", {}),
                })
                if known and error.code == "document_identity_changed":
                    state.reason = "tool_error"
                    return {"next_node": "recover"}
                return {"next_node": "plan"}
            check()
            new, excluded = state.accumulate(observed["sources"],
                                             self.limits.evidence_items)
            state.events.append({"kind": "tool", "tool": action["tool"],
                                 "arguments": args, "iteration": state.iterations,
                                 "new_evidence_ids": new, "excluded_evidence_ids": excluded,
                                 "observed_evidence_ids": [evidence_identity(s)
                                     for s in observed["sources"]],
                                 "metrics": getattr(self.backend, "last_metrics", {}),
                                 "documents": observed["documents"],
                                 "evidence_ids": list(state.evidence),
                                 "seconds": self.clock() - before,
                                 "assessment": assess(state)})
            return {"next_node": "plan"}

        def recover_node(graph: AgentGraphState):
            nonlocal recovery_reason
            state = graph["agent"]
            recoverable = {"invalid_tool_arguments", "planner_output_truncated",
                           "repeated_action_without_progress"}
            if (not final_attempted and state.reason in recoverable and not state.contradictions
                    and state.llm_calls < self.limits.llm_calls and state.evidence):
                assessment = assess(state)
                if (assessment["identity_verified"]
                        and assessment["requested_version_present"] is not False):
                    recovery_reason = state.reason
                    state.events.append({"kind": "grounded_recovery", "reason": recovery_reason,
                                         "evidence_ids": list(state.evidence)})
                    return {"next_node": "generate"}
            return {"next_node": "finish"}

        def generate_node(graph: AgentGraphState):
            nonlocal result
            state = graph["agent"]
            result = call(final=True)
            cited = {s.get("evidence_id") for s in result.get("sources", [])
                     if s.get("id") in result.get("cited_sources", [])}
            if recovery_reason is None and any(not set(r["evidence_ids"]) <= cited
                   for r in state.requirements):
                result.update(abstained=True,
                              abstention_reason="requirement_evidence_excluded",
                              answer="Falta evidencia requerida en la respuesta final.",
                              cited_sources=[])
            state.reason = (result.get("abstention_reason") or "answer")
            state.status = "abstained" if result.get("abstained") else "answered"
            return {"next_node": "finish"}

        def finish_node(graph: AgentGraphState):
            nonlocal result
            state = graph["agent"]
            if state.status == "running":
                state.status = "abstained"
                result = None
            return {}

        def tracked(name, node):
            def execute(graph):
                graph_nodes.append(name)
                try:
                    return node(graph)
                except TimeoutError:
                    state.reason = "time_budget"
                except InterruptedError as error:
                    state.reason = str(error)
                except (ValueError, TypeError, KeyError):
                    state.reason = ("generation_failed" if name == "generate"
                                    else "invalid_action_or_contract")
                except Exception:
                    state.reason = "generation_failed"
                return {"next_node": "recover" if name == "plan" else "finish"}
            return execute

        graph = StateGraph(AgentGraphState)
        for name, node in (("plan", plan_node), ("review", review_node), ("tool", tool_node),
                           ("recover", recover_node), ("generate", generate_node),
                           ("finish", finish_node)):
            graph.add_node(name, tracked(name, node))
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", next_node, ["tool", "review", "recover", "finish"])
        graph.add_conditional_edges("tool", next_node, ["plan", "recover", "finish"])
        graph.add_conditional_edges("review", next_node, ["plan", "generate", "finish"])
        graph.add_conditional_edges("recover", next_node, ["generate", "finish"])
        graph.add_edge("generate", "finish")
        graph.add_edge("finish", END)
        with self.backend.session():
            graph.compile().invoke({"agent": state},
                                   config={"recursion_limit": self.limits.llm_calls * 3 + 8})
        if (state.reason == "insufficient_evidence" and not state.evidence
                and any(e.get("error") for e in state.events if e["kind"] == "tool")):
            state.reason = "tool_error"
        failure_messages = {
            "planner_output_truncated": "El planificador alcanzó su límite de salida "
                "antes de completar la decisión. La consulta quedó incompleta.",
            "time_budget": "La ejecución agotó el tiempo antes de completar la consulta. "
                "No se ha podido evaluar si la documentación permite responder.",
            "tool_error": "La consulta no pudo completarse por un error de herramienta. "
                "No se ha determinado la suficiencia documental.",
            "generation_failed": "Se produjo un fallo técnico al generar la respuesta.",
            "invalid_action_or_contract": "El agente produjo una acción no válida; "
                "la consulta se detuvo sin evaluar la suficiencia documental.",
            "invalid_tool_arguments": "El agente preparó argumentos no válidos para la búsqueda.",
            "cancelled": "La ejecución se ha cancelado antes de completar la consulta.",
        }
        if state.reason in {"llm_budget", "tool_budget", "retrieval_budget", "token_budget"}:
            failure_messages[state.reason] = (
                "La ejecución alcanzó su límite configurado antes de completar la consulta.")
        output = result or {
            "answer": failure_messages.get(state.reason,
                "No hay evidencia documental suficiente para responder con garantías."),
            "sources": [], "cited_sources": [], "abstained": True,
            "abstention_reason": state.reason,
        }
        output.update({
            "run_id": state.run_id, "answer_mode": "agentic_rag",
            "termination_reason": state.reason,
            "recovery_reason": recovery_reason,
            "sufficiency": assess(state), "missing_information": state.missing,
            "evidence": list(state.evidence.values()),
            "iterations": state.iterations, "queries": state.queries,
            "remaining_budget": {
                "tokens": max(0, self.limits.total_tokens - state.tokens),
                "seconds": max(0, remaining()),
                "llm_calls": self.limits.llm_calls - state.llm_calls,
                "tool_calls": self.limits.tool_calls - state.tool_calls,
            },
            "tools_executed": [e for e in state.events if e["kind"] == "tool"],
            "trace": {"events": state.events, "limits": asdict(self.limits),
                      "system_filter": state.system, "orchestrator": "langgraph",
                      "graph_nodes": graph_nodes,
                      "final_generation": output.get("trace")},
            "limitations": ["Experimental model sufficiency; not expert reviewed",
                            "Citation IDs do not establish semantic support",
                            "Figure search uses metadata, not pixel interpretation"],
            "metrics": {**output.get("metrics", {}), **self.token_metrics,
                        "llm_calls": state.llm_calls, "tool_calls": state.tool_calls,
                        "accounted_tokens": state.tokens,
                        "invalid_actions": int(bool({state.reason, recovery_reason} & {
                            "invalid_action_or_contract", "invalid_tool_arguments"})) + sum(
                            e["kind"] == "initial_search_recovery"
                            or (e["kind"] == "tool" and e.get("executed") is False)
                            for e in state.events),
                        "total_seconds": self.clock() - started,
                        "budget_exhausted": state.reason in {
                            "llm_budget", "tool_budget", "retrieval_budget", "token_budget",
                            "time_budget"}, "citation_semantic_support": None},
        })
        self.backend.persist(output)
        return output
