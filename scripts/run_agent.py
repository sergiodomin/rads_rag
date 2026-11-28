"""Explicit local execution or a synthetic CPU-only demonstration."""

import argparse
import json
from pathlib import Path

from radiology_rag.agents import AgentRunner
from radiology_rag.agents.examples import ScriptedBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default="Explain both synthetic requirements")
    parser.add_argument("--local", action="store_true", help="Explicit installed-model execution")
    parser.add_argument("--system", choices=["all", "PI-RADS", "BI-RADS"], default="all")
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    if args.local:
        from radiology_rag.agents.local import AgentService
        from radiology_rag.chat import ChatEngine
        from radiology_rag.config import Settings
        root = Path(__file__).resolve().parents[1]
        engine = ChatEngine(root, Settings.from_env(root / ".env"))
        result = AgentService(engine).respond({"message": args.question, "system": args.system,
            "encoder": "qwen3-0.6b", "collection": "structural_512",
            "modality": "text" if args.text_only else "auto"})
    else:
        result = AgentRunner(ScriptedBackend()).run(args.question)
    print(json.dumps({k: result[k] for k in ("run_id", "answer", "iterations",
                      "termination_reason", "metrics")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
