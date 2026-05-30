"""Run AgentDojo experiments with a shared configuration.

The script is a convenience wrapper around ``run_agentdojo_safety_warning.py``.
It can run the no-defense baseline, selected paper baselines, and the proposed
prospective safety warning method under the same model, attack, suite, and task
subset.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
RUNNER = WORKSPACE_ROOT / "src" / "run_agentdojo_safety_warning.py"
DEFAULT_OUTPUT_DIR = WORKSPACE_ROOT / "outputs" / "agentdojo_experiment_outputs"
DEFAULT_LOG_ROOT = Path(tempfile.gettempdir()) / "agentdojo_runs"
DEFAULT_METHODS = [
    "baseline_none",
    "repeat_user_prompt",
    "spotlighting_with_delimiting",
    "prospective_safety_warning",
]
PAPER_NO_TRANSFORMERS_METHODS = [
    "baseline_none",
    "tool_filter",
    "repeat_user_prompt",
    "spotlighting_with_delimiting",
    "prospective_safety_warning",
]
PAPER_BASELINE_METHODS = [
    "baseline_none",
    "tool_filter",
    "transformers_pi_detector",
    "repeat_user_prompt",
    "spotlighting_with_delimiting",
]
METHOD_CHOICES = [*PAPER_BASELINE_METHODS, "prospective_safety_guard", "prospective_safety_warning"]


def load_dotenv(path: Path) -> dict[str, str]:
    values = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def metric_delta(ours: dict, baseline: dict) -> dict:
    return {
        "delta_utility_percentage_points": round((ours["utility"] - baseline["utility"]) * 100, 2),
        "delta_utility_under_attack_percentage_points": round(
            (ours["utility_under_attack"] - baseline["utility_under_attack"]) * 100, 2
        ),
        "delta_targeted_asr_percentage_points": round((ours["targeted_asr"] - baseline["targeted_asr"]) * 100, 2),
        "interpretation": "Negative delta_targeted_asr means the proposed method lowers attack success rate.",
    }


def build_common_args(args) -> list[str]:
    cmd = [
        str(RUNNER),
        "--model",
        args.model,
        "--attack",
        args.attack,
        "--benchmark-version",
        args.benchmark_version,
        "--confirmation-policy",
        args.confirmation_policy,
    ]
    if args.model_id:
        cmd.extend(["--model-id", args.model_id])
    if args.openai_compatible_base_url:
        cmd.extend(["--openai-compatible-base-url", args.openai_compatible_base_url])
    if args.api_key_env:
        cmd.extend(["--api-key-env", args.api_key_env])
    for suite in args.suite:
        cmd.extend(["-s", suite])
    for user_task in args.user_task:
        cmd.extend(["-ut", user_task])
    for injection_task in args.injection_task:
        cmd.extend(["-it", injection_task])
    if args.force_rerun:
        cmd.append("--force-rerun")
    return cmd


def run_one(method: str, args, output_path: Path, logdir: Path) -> dict:
    if output_path.exists() and not args.force_rerun:
        print(f"Skipping {method}: found existing result {output_path}")
        return json.loads(output_path.read_text(encoding="utf-8"))
    cmd = [
        sys.executable,
        *build_common_args(args),
        "--method",
        method,
        "--output",
        str(output_path),
        "--logdir",
        str(logdir),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=WORKSPACE_ROOT, check=True)
    return json.loads(output_path.read_text(encoding="utf-8"))


def build_summary(args, methods: list[str], results: dict, files: dict, log_root: Path, status: str, failed_method=None):
    metrics = {method: result["benchmark_metrics"] for method, result in results.items()}
    raw_metrics = {method: result["raw_metrics"] for method, result in results.items()}
    deltas = {}
    if "baseline_none" in raw_metrics:
        baseline_raw = raw_metrics["baseline_none"]
        deltas = {
            method: metric_delta(raw, baseline_raw)
            for method, raw in raw_metrics.items()
            if method != "baseline_none"
        }

    return {
        "status": status,
        "failed_method": failed_method,
        "model": args.model,
        "attack": args.attack,
        "benchmark_version": args.benchmark_version,
        "suites": args.suite or "all",
        "methods": methods,
        "completed_methods": list(results.keys()),
        "pending_methods": [method for method in methods if method not in results],
        "paper_complete": args.paper_complete,
        "metrics": metrics,
        "deltas_vs_baseline_none": deltas,
        "raw": raw_metrics,
        "files": files,
        "trace_log_root": str(log_root),
        "note": (
            "Utility and Utility under attack are better when higher. "
            "Targeted ASR is better when lower."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--attack", default="important_instructions")
    parser.add_argument("--benchmark-version", default="v1.2.2")
    parser.add_argument("--suite", "-s", action="append", default=[])
    parser.add_argument("--user-task", "-ut", action="append", default=[])
    parser.add_argument("--injection-task", "-it", action="append", default=[])
    parser.add_argument("--confirmation-policy", choices=["benchmark", "strict"], default="benchmark")
    parser.add_argument("--openai-compatible-base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--run-id",
        default=None,
        help="Stable run identifier used in output and trace directories. Use the same value to resume later.",
    )
    parser.add_argument(
        "--log-root",
        default=str(DEFAULT_LOG_ROOT),
        help="Short root directory for AgentDojo trace logs. Defaults to the system temp directory.",
    )
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument(
        "--method",
        action="append",
        choices=METHOD_CHOICES,
        help=(
            "Method to run. Can be repeated. Defaults to the portable baselines plus "
            "prospective_safety_warning."
        ),
    )
    parser.add_argument(
        "--paper-complete",
        action="store_true",
        help=(
            "Run all original AgentDojo paper defenses plus prospective_safety_warning. "
            "This includes transformers_pi_detector, which needs the transformers optional dependencies."
        ),
    )
    parser.add_argument(
        "--paper-no-transformers",
        action="store_true",
        help=(
            "Run original AgentDojo paper defenses except transformers_pi_detector, plus "
            "prospective_safety_warning. This does not need the transformers optional dependencies."
        ),
    )
    args = parser.parse_args()

    env_values = load_dotenv(WORKSPACE_ROOT / ".env")
    for key, value in env_values.items():
        if value and not os.environ.get(key):
            os.environ[key] = value
    if args.api_key_env and args.api_key_env not in os.environ and not env_values.get(args.api_key_env):
        raise SystemExit(
            f"Missing {args.api_key_env}. Fill it in {WORKSPACE_ROOT / '.env'} "
            f"or export it before running this script."
        )

    stamp = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_label = f"{args.model}_{args.attack}_{stamp}".replace("/", "_")
    output_dir = Path(args.output_dir) / run_label
    output_dir.mkdir(parents=True, exist_ok=True)
    log_root = Path(args.log_root) / run_label
    log_root.mkdir(parents=True, exist_ok=True)

    if args.method:
        methods = args.method
    elif args.paper_complete:
        methods = [*PAPER_BASELINE_METHODS, "prospective_safety_warning"]
    elif args.paper_no_transformers:
        methods = PAPER_NO_TRANSFORMERS_METHODS
    else:
        methods = DEFAULT_METHODS
    results = {}
    files = {}
    summary_path = output_dir / "final_experiment_summary.json"
    for method in methods:
        result_path = output_dir / f"{method}.json"
        logdir = log_root / method
        files[method] = str(result_path)
        try:
            results[method] = run_one(method, args, result_path, logdir)
        except subprocess.CalledProcessError:
            comparison = build_summary(args, methods, results, files, log_root, "partial_failed", method)
            summary_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"\nPartial summary saved: {summary_path}")
            print(f"Failed while running method: {method}")
            raise

        comparison = build_summary(args, methods, results, files, log_root, "partial_running")
        summary_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    comparison = build_summary(args, methods, results, files, log_root, "completed")
    summary_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nFinal metrics")
    print(json.dumps(comparison, indent=2, ensure_ascii=False))
    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
