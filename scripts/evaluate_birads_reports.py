"""Replay labelled BI-RADS reports locally, with restartable checkpoints."""

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path

import httpx

from radiology_rag.config import Settings
from radiology_rag.evaluation.birads_reports import (
    CATEGORIES,
    CONTEXT_TOKENS,
    MAX_REPORT_CHARS,
    OUTPUT_TOKENS,
    SYSTEM_PROMPT,
    ReportModelError,
    classify_report,
)
from radiology_rag.evaluation.model_trial import MODELS
from radiology_rag.generation.local_runtime import ensure_local_runtime

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/birads-report-benchmark"
OTHER = ("abstention", "model_error", "invalid_input")
FIRST_PAIRED_CASES = 100


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_reports():
    sample = read_jsonl(DATA / "benchmark_input.jsonl")
    labels = {row["id"]: str(row["reference_birads"])
              for row in read_jsonl(DATA / "benchmark_labels.jsonl")}
    prepared = [(row["id"], labels[row["id"]], row["findings"], False) for row in sample]
    manifest = json.loads((DATA / "benchmark_manifest.json").read_text(encoding="utf-8"))
    assessment = re.compile(manifest["excluded_explicit_assessment_pattern"], re.I)
    with (DATA / "BIRADS_radiology_reports.csv").open(encoding="utf-8-sig", newline="") as stream:
        remaining = []
        for row in csv.DictReader(stream, delimiter=";"):
            if row["ID_R"] in labels:
                continue
            findings = " ".join(row["Observations"].split())
            explicit = bool(assessment.search(findings))
            if explicit:
                findings = " ".join(
                    fragment for fragment in re.split(r"(?<=[.!?;])\s+", findings)
                    if not assessment.search(fragment)
                )
            remaining.append((row["ID_R"], row["BI-RADS"].strip(), findings, explicit))
    random.Random(42).shuffle(remaining)
    return prepared + remaining


def metrics(records, total):
    matrix = {label: dict.fromkeys((*CATEGORIES, *OTHER), 0) for label in CATEGORIES}
    for row in records:
        matrix[row["reference"]][row["prediction"]] += 1
    per_class = {}
    for label in CATEGORIES:
        true_positive = matrix[label][label]
        support = sum(matrix[label].values())
        predicted = sum(values[label] for values in matrix.values())
        if support:
            per_class[label] = {"support": support, "recall": true_positive / support,
                                "precision": true_positive / predicted if predicted else 0,
                                "f1": 2 * true_positive / (support + predicted)}
    count = len(records)
    if not count:
        return {"processed": 0, "total": total}
    predicted_count = sum(row["prediction"] in CATEGORIES for row in records)
    correct = sum(row["reference"] == row["prediction"] for row in records)
    return {
        "processed": count, "total": total, "correct": correct, "accuracy": correct / count,
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(per_class),
        "coverage": predicted_count / count,
        "accuracy_if_predicted": correct / predicted_count if predicted_count else None,
        "cited_literal_fragment": sum(row["has_evidence"] for row in records) / count,
        **{key: sum(row["prediction"] == key for row in records) for key in OTHER},
        "seconds": sum(row["seconds"] for row in records),
        "per_class": per_class, "confusion_matrix": matrix,
    }


def write_metrics(output, model, records, sample_ids, prefix_ids, clean_ids, target):
    report = {
        "model": model,
        "all": metrics(records, target),
        "sample": metrics([r for r in records if r["id"] in sample_ids], len(sample_ids)),
        "first_paired_cases": metrics(
            [r for r in records if r["id"] in prefix_ids], len(prefix_ids)
        ),
        "originally_without_a_detected_assessment": metrics(
            [r for r in records if r["id"] in clean_ids], len(clean_ids)
        ),
    }
    destination = output / f"{model}-metrics.json"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def wait_for_gpu(limit):
    def temperature():
        return int(subprocess.check_output([
            "nvidia-smi", "--id=0", "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
        ], timeout=5, text=True).strip())

    current = temperature()
    if current < limit:
        return
    print(f"RTX a {current} °C, pausa hasta bajar a {limit - 7} °C", flush=True)
    while current > limit - 7:
        time.sleep(10)
        current = temperature()


def evaluate(root, output, models, reports, *, sample_size, temperature_limit=None,
             prepared_only=False):
    settings = Settings.from_env(root / ".env")
    if not settings.is_local:
        raise ValueError("La evaluación requiere Ollama local.")
    ensure_local_runtime(root, settings)
    output.mkdir(parents=True, exist_ok=True)
    corpus_digest = hashlib.sha256(json.dumps(reports).encode()).hexdigest()
    if prepared_only:
        reports = reports[:sample_size]
    target_ids = {row[0] for row in reports}
    sample_ids = {row[0] for row in reports[:sample_size]}
    prefix_size = min(FIRST_PAIRED_CASES, sample_size)
    prefix_ids = {row[0] for row in reports[:prefix_size]}
    clean_ids = {row[0] for row in reports if not row[3]}
    scopes = [reports[:prefix_size], reports[prefix_size:sample_size], reports[sample_size:]]
    with httpx.Client(base_url=settings.base_url, timeout=100, trust_env=False) as client:
        tags_response = client.get("/api/tags")
        tags_response.raise_for_status()
        tags = {entry["name"]: entry["digest"] for entry in tags_response.json()["models"]}
        protocol = {
            "model_digests": {model: tags[MODELS[model][1]] for model in models},
            "classifier_sha256": hashlib.sha256(
                (ROOT / "src/radiology_rag/evaluation/birads_reports.py").read_bytes()
            ).hexdigest(),
            "prompt": SYSTEM_PROMPT, "context_tokens": CONTEXT_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
            "reports_sha256": corpus_digest,
        }
        protocol_path = output / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("El protocolo cambió. Usa un directorio de resultados nuevo.")
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        for scope in scopes:
            for model in models:
                checkpoint = output / f"{model}-predictions.jsonl"
                records = read_jsonl(checkpoint) if checkpoint.exists() else []
                records = [row for row in records if row["id"] in target_ids]
                done = {row["id"] for row in records}
                if not any(identifier not in done for identifier, *_ in scope):
                    if records:
                        write_metrics(
                            output, model, records, sample_ids, prefix_ids, clean_ids, len(reports)
                        )
                    continue
                print(f"{model} · {len(done)}/{len(reports)} completados", flush=True)
                consecutive_errors = 0
                with checkpoint.open("a", encoding="utf-8") as stream:
                    for identifier, reference, report, _ in scope:
                        if identifier in done:
                            continue
                        if temperature_limit and len(records) % 4 == 0:
                            wait_for_gpu(temperature_limit)
                        started = time.monotonic()
                        if not report or len(report) > MAX_REPORT_CHARS:
                            prediction, evidence = "invalid_input", False
                        else:
                            try:
                                result = classify_report(client, model, report, keep_alive="3m")
                            except ReportModelError as error:
                                if isinstance(error.__cause__, httpx.HTTPError):
                                    consecutive_errors += 1
                                    if consecutive_errors == 3:
                                        message = "Tres fallos consecutivos de Ollama."
                                        raise RuntimeError(message) from error
                                prediction, evidence = "model_error", False
                            else:
                                consecutive_errors = 0
                                prediction = result["category"] or "abstention"
                                evidence = bool(result["evidence"])
                        row = {"id": identifier, "reference": reference, "prediction": prediction,
                               "has_evidence": evidence, "seconds": time.monotonic() - started}
                        stream.write(json.dumps(row) + "\n")
                        stream.flush()
                        records.append(row)
                        if len(records) % 10 == 0:
                            write_metrics(
                                output, model, records, sample_ids, prefix_ids, clean_ids,
                                len(reports),
                            )
                            print(f"{model} · {len(records)}/{len(reports)}", flush=True)
                write_metrics(
                    output, model, records, sample_ids, prefix_ids, clean_ids, len(reports)
                )
                client.post("/api/generate", json={
                    "model": MODELS[model][1], "keep_alive": 0,
                }).raise_for_status()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append")
    parser.add_argument("--prepared-only", action="store_true",
                        help="Evalúa solo la muestra fija y reutiliza sus predicciones guardadas.")
    parser.add_argument("--gpu-temperature-limit", type=int, choices=range(65, 89),
                        metavar="°C", help="Pausa la GPU NVIDIA al alcanzar este umbral.")
    parser.add_argument("--output", type=Path, default=ROOT / "output/birads-report-evaluation")
    args = parser.parse_args()
    sample_size = len(read_jsonl(DATA / "benchmark_input.jsonl"))
    evaluate(ROOT, args.output, args.model or list(reversed(MODELS)),
             load_reports(), sample_size=sample_size,
             temperature_limit=args.gpu_temperature_limit, prepared_only=args.prepared_only)


if __name__ == "__main__":
    main()
