"""CLAR-Causal Round 6 — Protocol & Implementation Manifest SHA-256 Freeze Utility."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROUND6_DIR = Path(__file__).resolve().parent.parent
PROTO_DIR = ROUND6_DIR / "protocols"

PRODUCTION_FILES: tuple[str, ...] = (
    "protocols/seed_guard_r6.py",
    "communication/contracts.py",
    "communication/timing.py",
    "encoders/semantic_encoders.py",
    "evaluators/immutable_verifier_r6.py",
    "recipient-models/ollama_client.py",
    "advisor/advisory_credit.py",
    "advisor/gating.py",
    "retrieval/advisory_retrieval.py",
    "hermes/clar_advisor_r6.py",
    "benchmarks/task_suite_r6.py",
    "cooperation/generalized_cooperation_r6.py",
    "meta-learning/bounded_advisory_meta.py",
    "hardware/behavioral_fidelity_r6.py",
    "reference/advisory_credit_ref.py",
    "experiments/meta_learning_loader_r6.py",
    "experiments/run_r6_suite.py",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_confirm_protocol() -> None:
    ts = datetime.now(timezone.utc).isoformat()
    manifest = {
        "round": 6,
        "frozen_utc": ts,
        "files": {rel: sha256_file(ROUND6_DIR / rel) for rel in PRODUCTION_FILES},
    }
    manifest_path = PROTO_DIR / "implementation_manifest_r6.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    protocol = {
        "round": 6,
        "frozen_utc": ts,
        "primary_recipient": "qwen3:4b-q4_K_M",
        "secondary_recipients": [
            "qwen3:0.6b",
            "qwen3:8b",
            "deepseek-r1:7b-qwen-distill-q8_0",
        ],
        "confirm_task_count": 100,
        "confirm_r6_03_stratified_count": 25,
        "confirm_r6_05_stratified_count": 15,
        "confirm_families": [
            "software_engineering",
            "mathematical_reasoning",
            "scientific_research",
            "systems_troubleshooting",
            "sequential_workflows",
        ],
        "confirm_numerical_seeds": list(range(69001, 69021)),
        "confirm_hardware_seeds": list(range(69021, 69026)),
        "preregistered_tolerances": {
            "noninferiority_margin": 0.03,
            "harm_penalty_lambda": 2.0,
            "class_a_max_disagreement": 0.0,
            "class_b_max_mean_regret": 0.003,
            "class_c_max_mean_regret": 0.015,
            "class_c_min_top1_in_top5_recall": 0.95,
            "class_c_min_speedup_vs_cpu_fp32": 1.50,
        },
        "manifest_sha256": sha256_file(manifest_path),
    }
    proto_path = PROTO_DIR / "protocol_r6_confirm.json"
    proto_path.write_text(json.dumps(protocol, indent=2))
    print(f"Froze {manifest_path} ({len(PRODUCTION_FILES)} files) and {proto_path}")


if __name__ == "__main__":
    freeze_confirm_protocol()
