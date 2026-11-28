"""Evaluate a local LLM judge against four labeled synthetic cases."""

import argparse
import json
import re
import time
from pathlib import Path

from radiology_rag.chat import ChatEngine
from radiology_rag.config import Settings
from radiology_rag.evaluation.claim_support import CASES, judge_claim
from radiology_rag.evaluation.lab_dataset import atomic_json
from radiology_rag.generation.vision import VisualRAG


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Local Agentic RAG run ID")
    parser.add_argument("--claim", help="One claim from that response")
    parser.add_argument("--source", help="ID of the source cited for the claim")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cases = CASES
    report = "claim_judge_synthetic.json"
    if any((args.run, args.claim, args.source)):
        if not (args.run and re.fullmatch(r"[a-f0-9]{32}", args.run)
                and args.claim and args.source and re.fullmatch(r"S[1-9][0-9]*", args.source)):
            parser.error("Provide --run, --claim and --source together")
        path = root / "output/agent/runs" / f"{args.run}.json"
        run = json.loads(path.read_text(encoding="utf-8"))
        cited = run.get("cited_sources", [])
        source = next((s for s in run["sources"] if s["id"] == args.source), None)
        if not source or args.source not in cited or source.get("evidence_type") == "image":
            parser.error("Choose a cited text source from the run")
        question = run["queries"][0]["query"] if run.get("queries") else ""
        if not question:
            parser.error("The run does not contain a recorded query")
        cases = [{"id": args.run, "question": question, "claim": args.claim,
                  "source_id": args.source, "excerpt": source["text"]}]
        report = f"claim_judge_{args.run}_{args.source}.json"
    settings = Settings.from_env(root / ".env")
    if not settings.is_local:
        raise SystemExit("This experiment requires Ollama local.")
    visual = VisualRAG(ChatEngine(root, settings))
    profile = visual.spec()

    def generate(messages, schema):
        visual.budget(profile, messages, False)
        return visual.generate(profile, messages, response_format=schema).content

    rows = []
    for case in cases:
        start = time.perf_counter()
        row = {"id": case["id"], "expected": case.get("expected")}
        try:
            row.update(judge_claim(generate, case))
        except ValueError as exc:
            row.update(verdict="invalid", error=str(exc))
        row["seconds"] = round(time.perf_counter() - start, 2)
        rows.append(row)
    result = {"model": profile["model"], "digest": profile["ollama_digest"], "cases": rows}
    if cases is CASES:
        result["correct"] = sum(row["verdict"] == row["expected"] for row in rows)
    atomic_json(root / "output/lab" / report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
