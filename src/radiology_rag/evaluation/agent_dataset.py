"""Append draft development controls without touching existing groups or test."""

import json
from copy import deepcopy

from radiology_rag.evaluation.lab_dataset import validate_dataset


def development_dataset(data, template):
    result = deepcopy(data)
    existing = {c["id"] for c in result["cases"]}
    changed = False
    for control in template["new_controls"]:
        identifier = control["id"] + "-es"
        if identifier in existing:
            continue
        result["cases"].append({
            "id": identifier, "group_id": control["id"], "split": "dev", "language": "es",
            "question": control["question"], "type": control["type"], "system": "all",
            "history": [], "answerable": False, "evidence": [],
            "reference_answer": "", "review_status": "draft",
            "review_notes": control["reason"] + " Provisional ambiguity/availability control.",
        })
        changed = True
    if changed:
        result["revision"] += 1
    groups = set(template["existing_dev_groups"]) | {c["id"] for c in template["new_controls"]}
    result["agent_development_ids"] = [c["id"] for c in result["cases"]
                                       if c["split"] == "dev" and c["group_id"] in groups]
    return validate_dataset(result)


def load_template(root):
    path = root / "data/templates/agent_development.v1.json"
    return json.loads(path.read_text(encoding="utf-8"))
