"""Replay the locally prepared generator comparison without changing the chat model."""

import json
import time

import httpx

from radiology_rag.chat import BusyError

MODELS = {
    "qwen": ("Qwen3-VL 2B", "qwen3-vl:2b-instruct-q4_K_M"),
    "medgemma": ("MedGemma 2 E4B", "medgemma2-e4b-iq3-xxs:latest"),
}
FORMAT_RULES = (
    "Devuelve un único objeto JSON con answer, abstain y source_ids. "
    "No incluyas citas ni Markdown dentro de answer. "
    "Coloca las referencias únicamente en source_ids. Si falta evidencia, usa exactamente "
    '{"answer":"","abstain":true,"source_ids":[]}.'
)


def response_contract(case):
    source_ids = [source["id"] for source in case["sources"]]
    choice = case.get("expected") is not None
    answer = ({"type": "string", "enum": ["", "A", "B", "C", "D"]} if choice else
              {"type": "string", "maxLength": 420})
    instructions = ("Si puedes responder, answer contiene solo la letra elegida."
                    if choice else "Si puedes responder, escribe una o dos frases breves.")
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {"answer": answer, "abstain": {"type": "boolean"},
                       "source_ids": {"type": "array", "maxItems": len(source_ids),
                                      "items": {"type": "string", "enum": source_ids}}},
        "required": ["answer", "abstain", "source_ids"],
    }
    return schema, f"{FORMAT_RULES} {instructions}"


def load_trial(root):
    directory = root / "output" / "medgemma2-comparison"
    try:
        cases = json.loads((directory / "cases.json").read_text(encoding="utf-8"))
        protocol = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        message = "La batería de comparación todavía no está preparada localmente."
        raise ValueError(message) from error
    return cases, protocol


def trial_cases(root):
    cases, protocol = load_trial(root)
    return {
        "cases": [{key: case[key] for key in ("id", "batch", "question", "system")}
                  for case in cases],
        "models": [{"id": key, "label": label} for key, (label, _) in MODELS.items()],
        "context_tokens": protocol["context_tokens"],
    }


def run_trial(engine, payload):
    case_id, model_id = payload.get("case"), payload.get("model")
    if not isinstance(case_id, str) or not isinstance(model_id, str) or model_id not in MODELS:
        raise ValueError("Elige una pregunta y un modelo disponibles.")
    if not engine.settings.is_local:
        raise ValueError("La comparación requiere Ollama local.")
    cases, protocol = load_trial(engine.root)
    case = next((item for item in cases if item["id"] == case_id), None)
    if case is None:
        raise ValueError("La pregunta no pertenece a la batería local.")
    label, model_name = MODELS[model_id]
    schema, instructions = response_contract(case)
    request = json.dumps({k: case[k] for k in ("question", "sources")}, ensure_ascii=False)
    if not engine._lock.acquire(blocking=False):
        raise BusyError("Ya hay una consulta o evaluación en curso.")
    try:
        engine.release_encoder()
        engine._phase = "generating"
        with httpx.Client(
            base_url=engine.settings.base_url, timeout=100, trust_env=False,
        ) as client:
            tags = client.get("/api/tags")
            tags.raise_for_status()
            digests = {item["name"]: item["digest"] for item in tags.json()["models"]}
            if not digests.get(model_name) or digests[model_name] != protocol["models"][model_name]:
                raise ValueError(f"{label} no coincide con la versión de la prueba guardada.")
            started = time.perf_counter()
            response = client.post("/api/chat", json={
                "model": model_name, "stream": False, "think": False, "keep_alive": 0,
                "format": schema, "messages": [
                    {"role": "system", "content": f"{protocol['system_prompt']}\n{instructions}"},
                    {"role": "user", "content": request},
                ],
                "options": {"num_ctx": protocol["context_tokens"],
                            "num_predict": protocol["output_tokens"], "num_batch": 64,
                            "temperature": 0, "seed": 42},
            })
            elapsed = time.perf_counter() - started
            response.raise_for_status()
            result = response.json()
    except httpx.HTTPError as error:
        raise ValueError(f"Ollama local no completó la prueba de {label}.") from error
    finally:
        engine._phase = "ready"
        engine._lock.release()

    raw = result.get("message", {}).get("content", "")
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        answer = None
    valid = (isinstance(answer, dict) and isinstance(answer.get("answer"), str)
             and isinstance(answer.get("abstain"), bool)
             and isinstance(answer.get("source_ids"), list)
             and all(isinstance(s, str) for s in answer["source_ids"]))
    expected = case.get("expected")
    done_reason = result.get("done_reason")
    usable = valid and done_reason == "stop"
    absence = case["type"] == "absence"
    return {
        "model": label, "seconds": elapsed, "valid": valid, "done_reason": done_reason,
        "format_version": "v2",
        "answer": answer["answer"] if valid else raw,
        "abstained": answer["abstain"] if valid else None,
        "cited": answer["source_ids"] if valid else [],
        "sources": case["sources"], "expected": expected,
        "correct": (usable and not answer["abstain"] and
                    answer["answer"].strip().upper() == expected) if expected else None,
        "absence": absence,
        "strict_abstention": (usable and answer["abstain"] and not answer["source_ids"]
                              and not answer["answer"].strip()) if absence else None,
    }
