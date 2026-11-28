"""Add draft dev controls only; no GPU, inference, downloads or test changes."""

from pathlib import Path

from radiology_rag.evaluation.agent_dataset import development_dataset, load_template
from radiology_rag.evaluation.lab_dataset import DATASET, atomic_json, load_dataset

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = development_dataset(load_dataset(root), load_template(root))
    atomic_json(root / DATASET, data)
    print({"revision": data["revision"], "cases": len(data["cases"]),
           "agent_dev_cases": len(data["agent_development_ids"]), "new_controls": "draft"})
