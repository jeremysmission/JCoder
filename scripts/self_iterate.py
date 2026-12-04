"""Bounded JCoder self-iteration loop.

This script repeatedly evaluates a model, asks the JCoder agent to improve one
small failure slice, optionally runs tests/training hooks, and stops when the
score plateaus or regresses.

It is intentionally conservative:
- hard max cycle cap
- plateau patience
- regression stop by default
- no automatic git reset/revert
- no training-data generation from proprietary model outputs

The model server is the active provider (config/providers.yaml,
JCODER_PROVIDER, attach state) unless --provider, or --endpoint with --model,
says otherwise.  When no model server is running, or JCoder is detached,
the script says so and exits 2.  Only an explicit provider "legacy" selects
the old Ollama defaults (phi4:14b-q4_K_M at http://localhost:11434/v1).

Example:
    python scripts/self_iterate.py ^
      --rag --max-cycles 5 --patience 2 ^
      --test-target tests/test_retrieval_engine.py

    python scripts/self_iterate.py ^
      --provider strata ^
      --rag --max-cycles 5 --patience 2 ^
      --test-target tests/test_retrieval_engine.py
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent

# Used with provider "legacy" (no provider layer); also reachable with
# --model / --endpoint or JCODER_ITERATE_MODEL / JCODER_ITERATE_ENDPOINT.
LEGACY_MODEL = "phi4:14b-q4_K_M"
LEGACY_ENDPOINT = "http://localhost:11434/v1"


def _fix_stdout() -> None:
    if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
        import io

        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


@dataclass
class CommandResult:
    """Captured result from a subprocess step."""

    label: str
    command: list[str]
    returncode: int
    elapsed_s: float
    log_path: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@dataclass
class IterationConfig:
    """Configuration for a bounded self-iteration run."""

    # Both empty = the active provider decides (see _resolve_model_server).
    model: str
    endpoint: str
    eval_backend: str = "openai"
    provider: str = ""
    eval_set: str = str(_ROOT / "evaluation" / "agent_eval_set_200.json")
    output_root: str = str(_ROOT / "logs" / "self_iterate")
    max_cycles: int = 5
    patience: int = 2
    min_delta: float = 0.005
    regression_tolerance: float = 0.001
    allow_regression_retry: bool = False
    target_score: float = 0.95
    score_metric: str = "avg_score"
    max_eval_questions: int = 0
    categories: list[str] = field(default_factory=list)
    timeout_s: float = 180.0
    temperature: float = 0.1
    budget_usd: float = 0.0
    rag: bool = False
    rag_dir: str = ""
    rag_top_k: int = 5
    working_dir: str = str(_ROOT)
    no_agent: bool = False
    agent_backend: str = "openai"
    agent_model: str = ""
    agent_endpoint: str = ""
    agent_mode: str = "debug"
    agent_max_iterations: int = 8
    improve_commands: list[str] = field(default_factory=list)
    train_commands: list[str] = field(default_factory=list)
    test_targets: list[str] = field(default_factory=list)
    command_timeout_s: int = 900
    # The eval runs hundreds of questions and must not share the 900 s cap of
    # an improve/test command.  0 = no overall limit (each question is still
    # bounded by timeout_s).
    eval_timeout_s: int = 0


def _split_command(command: str) -> list[str]:
    """Split a user-provided command without invoking a shell."""
    parts = shlex.split(command, posix=os.name != "nt")
    if os.name == "nt":
        cleaned: list[str] = []
        for part in parts:
            if len(part) >= 2 and part[0] == part[-1] and part[0] in {"'", '"'}:
                part = part[1:-1]
            cleaned.append(part)
        return cleaned
    return parts


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def render_command_template(template: str, context: dict[str, Any]) -> str:
    """Render a command template while leaving unknown placeholders intact."""
    safe_context = _SafeFormatDict({k: str(v) for k, v in context.items()})
    return template.format_map(safe_context)


def _as_text(value: Any) -> str:
    """TimeoutExpired carries bytes on some platforms even with text=True."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _run_command(
    label: str,
    command: list[str],
    cwd: str,
    log_path: Path,
    timeout_s: int | None,
) -> CommandResult:
    """Run command and write stdout/stderr to a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            # Decode as UTF-8 explicitly: the children are told to write UTF-8
            # (PYTHONIOENCODING) but the default decoder here is the ANSI code
            # page, and one undecodable byte left stdout/stderr as None.
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        elapsed = time.monotonic() - t0
        output = [
            f"$ {' '.join(command)}",
            f"cwd: {cwd}",
            f"exit_code: {proc.returncode}",
            f"elapsed_s: {elapsed:.2f}",
            "",
            "[stdout]",
            proc.stdout or "",
            "",
            "[stderr]",
            proc.stderr or "",
        ]
        log_path.write_text("\n".join(output), encoding="utf-8", errors="replace")
        return CommandResult(label, command, proc.returncode, round(elapsed, 2), str(log_path))
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - t0
        output = [
            f"$ {' '.join(command)}",
            f"cwd: {cwd}",
            f"timeout_s: {timeout_s}",
            f"elapsed_s: {elapsed:.2f}",
            "",
            "[stdout]",
            _as_text(exc.stdout),
            "",
            "[stderr]",
            _as_text(exc.stderr),
        ]
        log_path.write_text("\n".join(output), encoding="utf-8", errors="replace")
        return CommandResult(label, command, 124, round(elapsed, 2), str(log_path))


def summarize_eval_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute model/eval summary from eval_results.json records."""
    if not results:
        return {
            "total": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "avg_score": 0.0,
            "min_score": 0.0,
            "max_score": 0.0,
            "per_category": {},
            "weakest_categories": [],
            "worst_5": [],
        }

    scores = [float(r.get("score", 0.0)) for r in results]
    passed = sum(1 for r in results if bool(r.get("passed", r.get("score", 0.0) >= 0.5)))
    per_cat_scores: dict[str, list[float]] = {}
    for r in results:
        cat = str(r.get("category", "unknown"))
        per_cat_scores.setdefault(cat, []).append(float(r.get("score", 0.0)))

    per_category = {
        cat: {
            "count": len(vals),
            "avg_score": round(sum(vals) / len(vals), 4),
            "pass_rate": round(sum(1 for v in vals if v >= 0.5) / len(vals), 4),
        }
        for cat, vals in sorted(per_cat_scores.items())
    }
    weakest_categories = sorted(
        [
            {"category": cat, **info}
            for cat, info in per_category.items()
        ],
        key=lambda item: (item["avg_score"], item["pass_rate"]),
    )[:5]
    worst_5 = [
        {
            "id": str(r.get("question_id", r.get("id", ""))),
            "category": str(r.get("category", "")),
            "score": round(float(r.get("score", 0.0)), 4),
        }
        for r in sorted(results, key=lambda item: float(item.get("score", 0.0)))[:5]
    ]

    return {
        "total": len(results),
        "passed": passed,
        "pass_rate": round(passed / len(results), 4),
        "avg_score": round(sum(scores) / len(scores), 4),
        "min_score": round(min(scores), 4),
        "max_score": round(max(scores), 4),
        "per_category": per_category,
        "weakest_categories": weakest_categories,
        "worst_5": worst_5,
    }


def load_eval_summary(eval_dir: Path) -> dict[str, Any]:
    """Load eval_results.json from an eval directory and summarize it."""
    results_path = eval_dir / "eval_results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing eval results: {results_path}")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    summary = summarize_eval_results(results)
    summary["results_path"] = str(results_path)
    return summary


def score_from_summary(summary: dict[str, Any], metric: str) -> float:
    """Return the configured scalar score from a summary dict."""
    if metric not in {"avg_score", "pass_rate"}:
        raise ValueError("score_metric must be 'avg_score' or 'pass_rate'")
    return float(summary.get(metric, 0.0))


def classify_progress(
    score: float,
    best_score: float | None,
    min_delta: float,
    regression_tolerance: float,
) -> tuple[str, float]:
    """Classify score against previous best."""
    if best_score is None:
        return "initial", 0.0
    delta = score - best_score
    if delta >= min_delta:
        return "improved", delta
    if delta < -regression_tolerance:
        return "regressed", delta
    return "stale", delta


def build_agent_prompt(
    summary: dict[str, Any],
    config: IterationConfig,
    cycle: int,
    eval_dir: Path,
) -> str:
    """Build the bounded improvement task sent to JCoder agent/Qwen."""
    worst = summary.get("worst_5", [])
    weak_cats = summary.get("weakest_categories", [])
    worst_lines = "\n".join(
        f"- {item['id']} ({item['category']}): score={item['score']:.4f}"
        for item in worst
    ) or "- none"
    cat_lines = "\n".join(
        f"- {item['category']}: avg={item['avg_score']:.4f}, pass={item['pass_rate']:.1%}"
        for item in weak_cats
    ) or "- none"
    test_text = ", ".join(config.test_targets) if config.test_targets else "targeted tests you choose"

    return f"""Run one bounded JCoder self-improvement cycle.

Current eval cycle: {cycle}
Current {config.score_metric}: {score_from_summary(summary, config.score_metric):.4f}
Eval results directory: {eval_dir}

Weakest categories:
{cat_lines}

Worst eval questions:
{worst_lines}

Your task:
1. Inspect the eval report/results and identify one small, defensible improvement.
2. Make the smallest code/config/doc patch that can improve real behavior.
3. Do not edit eval files, scoring code, or expected answers just to raise metrics.
4. Prefer retrieval, prompt, routing, timeout, or test robustness fixes over broad rewrites.
5. Run {test_text} before reporting done.
6. If no safe improvement is clear, write a short diagnostic note under logs/self_iterate
   and call task_complete instead of making risky changes.

Keep the patch narrow. The outer controller will re-run evaluation and stop if
scores plateau or regress."""


def _server_args(config: IterationConfig, model: str, endpoint: str) -> list[str]:
    """--model / --endpoint / --provider for a child command.

    With an endpoint the child gets exactly that server, as before.  Without
    one the child resolves the provider itself (it also finds the key).
    """
    args: list[str] = []
    if model:
        args.extend(["--model", model])
    if endpoint:
        args.extend(["--endpoint", endpoint])
    elif config.provider:
        args.extend(["--provider", config.provider])
    return args


def _eval_command(config: IterationConfig, eval_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(_ROOT / "scripts" / "run_eval_pipeline.py"),
        "--backend",
        config.eval_backend,
        *_server_args(config, config.model, config.endpoint),
        "--eval-set",
        config.eval_set,
        "--output-dir",
        str(eval_dir),
        "--temperature",
        str(config.temperature),
        "--timeout",
        str(config.timeout_s),
        "--budget",
        str(config.budget_usd),
        "--no-resume",
    ]
    if not config.endpoint and not config.provider:
        cmd.append("--active-provider")
    if config.max_eval_questions > 0:
        cmd.extend(["--max", str(config.max_eval_questions)])
    for category in config.categories:
        cmd.extend(["--category", category])
    if config.rag:
        cmd.append("--rag")
        cmd.extend(["--rag-top-k", str(config.rag_top_k)])
        if config.rag_dir:
            cmd.extend(["--rag-dir", config.rag_dir])
    return cmd


def _agent_command(config: IterationConfig, prompt: str) -> list[str]:
    endpoint = config.agent_endpoint or config.endpoint
    return [
        sys.executable,
        str(_ROOT / "main.py"),
        "agent",
        "run",
        prompt,
        # --backend names the protocol of an explicit endpoint; without an
        # endpoint the agent picks the backend from the provider.
        *(["--backend", config.agent_backend] if endpoint else []),
        *_server_args(config, config.agent_model or config.model, endpoint),
        "--working-dir",
        config.working_dir,
        "--mode",
        config.agent_mode,
        "--max-iterations",
        str(config.agent_max_iterations),
    ]


def _test_commands(config: IterationConfig) -> list[list[str]]:
    commands: list[list[str]] = []
    for target in config.test_targets:
        commands.append([sys.executable, "-m", "pytest", target, "-v", "--tb=short"])
    return commands


def _template_context(
    cycle: int,
    cycle_dir: Path,
    eval_dir: Path,
    summary: dict[str, Any],
    score: float,
    best_score: float,
) -> dict[str, Any]:
    worst_ids = ",".join(item["id"] for item in summary.get("worst_5", []))
    weak_cats = ",".join(item["category"] for item in summary.get("weakest_categories", []))
    return {
        "cycle": cycle,
        "cycle_dir": str(cycle_dir),
        "eval_dir": str(eval_dir),
        "score": f"{score:.4f}",
        "best_score": f"{best_score:.4f}",
        "worst_ids": worst_ids,
        "weak_categories": weak_cats,
    }


def _write_reports(run_dir: Path, manifest: dict[str, Any]) -> None:
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    lines = [
        "# JCoder Self-Iteration Report",
        "",
        f"Started: {manifest.get('started_at', '')}",
        f"Stopped: {manifest.get('stopped_at', '')}",
        f"Stop reason: {manifest.get('stop_reason', '')}",
        f"Best score: {manifest.get('best_score', 0):.4f}",
        f"Best cycle: {manifest.get('best_cycle', '-')}",
        "",
        "| Cycle | Score | Progress | Delta vs Best | Eval Dir |",
        "|-------|-------|----------|---------------|----------|",
    ]
    for item in manifest.get("cycles", []):
        lines.append(
            f"| {item['cycle']} | {item['score']:.4f} | {item['progress']} | "
            f"{item['delta_vs_best']:+.4f} | `{item['eval_dir']}` |"
        )
    lines.append("")
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_self_iteration(config: IterationConfig) -> dict[str, Any]:
    """Run the bounded evaluate-improve loop."""
    run_dir = Path(config.output_root) / f"run_{_utc_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "cycles": [],
        "best_score": 0.0,
        "best_cycle": None,
        "stop_reason": "",
    }

    best_score: float | None = None
    best_cycle: int | None = None
    stale_count = 0

    print("=" * 72)
    print("JCoder self-iteration")
    print(f"Run dir: {run_dir}")
    print(f"Model: {config.model or '(the provider default)'}")
    print(f"Endpoint: {config.endpoint or 'provider ' + (config.provider or '(active)')}")
    print("=" * 72)

    for cycle in range(1, config.max_cycles + 1):
        cycle_dir = run_dir / f"cycle_{cycle:02d}"
        eval_dir = cycle_dir / "eval"
        logs_dir = cycle_dir / "logs"
        cycle_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[cycle {cycle}] evaluating...")
        eval_result = _run_command(
            "eval",
            _eval_command(config, eval_dir),
            str(_ROOT),
            logs_dir / "eval.log",
            config.eval_timeout_s or None,
        )
        if not eval_result.ok:
            manifest["stop_reason"] = f"eval_failed_cycle_{cycle}"
            manifest["cycles"].append({
                "cycle": cycle,
                "score": 0.0,
                "progress": "eval_failed",
                "delta_vs_best": 0.0,
                "eval_dir": str(eval_dir),
                "commands": [asdict(eval_result)],
            })
            break

        summary = load_eval_summary(eval_dir)
        score = score_from_summary(summary, config.score_metric)
        progress, delta_vs_best = classify_progress(
            score,
            best_score,
            config.min_delta,
            config.regression_tolerance,
        )

        if best_score is None or score > best_score:
            best_score = score
            best_cycle = cycle

        if progress == "improved":
            stale_count = 0
        elif progress == "stale":
            stale_count += 1
        elif progress == "regressed":
            stale_count += 1

        cycle_record: dict[str, Any] = {
            "cycle": cycle,
            "score": score,
            "summary": summary,
            "progress": progress,
            "delta_vs_best": round(delta_vs_best, 4),
            "eval_dir": str(eval_dir),
            "commands": [asdict(eval_result)],
        }
        manifest["cycles"].append(cycle_record)
        manifest["best_score"] = best_score or 0.0
        manifest["best_cycle"] = best_cycle

        print(
            f"[cycle {cycle}] {config.score_metric}={score:.4f} "
            f"progress={progress} best={best_score:.4f}"
        )

        if score >= config.target_score:
            manifest["stop_reason"] = "target_score_reached"
            break
        if progress == "regressed" and not config.allow_regression_retry:
            manifest["stop_reason"] = "regression_detected"
            break
        if stale_count >= config.patience:
            manifest["stop_reason"] = "plateau_detected"
            break
        if cycle >= config.max_cycles:
            manifest["stop_reason"] = "max_cycles_reached"
            break

        improvement_steps: list[CommandResult] = []
        context = _template_context(
            cycle=cycle,
            cycle_dir=cycle_dir,
            eval_dir=eval_dir,
            summary=summary,
            score=score,
            best_score=best_score or score,
        )

        if not config.no_agent:
            print(f"[cycle {cycle}] running JCoder agent improvement step...")
            prompt = build_agent_prompt(summary, config, cycle, eval_dir)
            agent_result = _run_command(
                "agent_improve",
                _agent_command(config, prompt),
                str(_ROOT),
                logs_dir / "agent_improve.log",
                config.command_timeout_s,
            )
            improvement_steps.append(agent_result)
            if not agent_result.ok:
                manifest["stop_reason"] = f"agent_failed_cycle_{cycle}"
                cycle_record["commands"].extend(asdict(step) for step in improvement_steps)
                break

        for idx, template in enumerate(config.improve_commands, 1):
            rendered = render_command_template(template, context)
            print(f"[cycle {cycle}] running improve command {idx}...")
            result = _run_command(
                f"improve_command_{idx}",
                _split_command(rendered),
                str(_ROOT),
                logs_dir / f"improve_command_{idx}.log",
                config.command_timeout_s,
            )
            improvement_steps.append(result)
            if not result.ok:
                manifest["stop_reason"] = f"improve_command_failed_cycle_{cycle}"
                cycle_record["commands"].extend(asdict(step) for step in improvement_steps)
                break
        if manifest["stop_reason"]:
            break

        for idx, command in enumerate(_test_commands(config), 1):
            print(f"[cycle {cycle}] running test target {idx}...")
            result = _run_command(
                f"test_{idx}",
                command,
                str(_ROOT),
                logs_dir / f"test_{idx}.log",
                config.command_timeout_s,
            )
            improvement_steps.append(result)
            if not result.ok:
                manifest["stop_reason"] = f"tests_failed_cycle_{cycle}"
                cycle_record["commands"].extend(asdict(step) for step in improvement_steps)
                break
        if manifest["stop_reason"]:
            break

        for idx, template in enumerate(config.train_commands, 1):
            rendered = render_command_template(template, context)
            print(f"[cycle {cycle}] running train command {idx}...")
            result = _run_command(
                f"train_command_{idx}",
                _split_command(rendered),
                str(_ROOT),
                logs_dir / f"train_command_{idx}.log",
                config.command_timeout_s,
            )
            improvement_steps.append(result)
            if not result.ok:
                # Recorded once, below (this branch used to record the steps
                # here as well, duplicating every command of the cycle).
                manifest["stop_reason"] = f"train_command_failed_cycle_{cycle}"
                break

        cycle_record["commands"].extend(asdict(step) for step in improvement_steps)
        _write_reports(run_dir, manifest)
        if manifest["stop_reason"]:
            # A failed train command stops the run like every other failed
            # step; the loop used to carry on and evaluate the next cycle.
            break

    if not manifest["stop_reason"]:
        manifest["stop_reason"] = "completed"
    manifest["stopped_at"] = datetime.now(timezone.utc).isoformat()
    _write_reports(run_dir, manifest)

    print("\n" + "=" * 72)
    print(f"Stopped: {manifest['stop_reason']}")
    print(f"Best {config.score_metric}: {manifest['best_score']:.4f}")
    print(f"Report: {run_dir / 'report.md'}")
    print("=" * 72)
    return manifest


def _parse_args(argv: list[str] | None = None) -> IterationConfig:
    parser = argparse.ArgumentParser(description="Bounded JCoder self-iteration loop")
    parser.add_argument("--model", default=os.environ.get("JCODER_ITERATE_MODEL", ""),
                        help=f"Model name (default: the provider's model; {LEGACY_MODEL} "
                             f"with provider 'legacy')")
    parser.add_argument("--endpoint", default=os.environ.get("JCODER_ITERATE_ENDPOINT", ""),
                        help=f"OpenAI-compatible endpoint; bypasses the provider layer "
                             f"(with provider 'legacy': {LEGACY_ENDPOINT})")
    parser.add_argument("--provider", default="",
                        help="Provider profile from config/providers.yaml "
                             "(default: the active provider)")
    parser.add_argument("--eval-backend", default="local",
                        choices=["openai", "local", "ollama", "agent"],
                        help="run_eval_pipeline --backend: local (default) = the model "
                             "server chosen above; ollama = old name for local")
    parser.add_argument("--eval-set", default=str(_ROOT / "evaluation" / "agent_eval_set_200.json"))
    parser.add_argument("--output-root", default=str(_ROOT / "logs" / "self_iterate"))
    parser.add_argument("--max-cycles", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=0.005)
    parser.add_argument("--regression-tolerance", type=float, default=0.001)
    parser.add_argument("--allow-regression-retry", action="store_true")
    parser.add_argument("--target-score", type=float, default=0.95)
    parser.add_argument("--score-metric", default="avg_score", choices=["avg_score", "pass_rate"])
    parser.add_argument("--max-eval-questions", type=int, default=0)
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--budget", type=float, default=0.0)
    parser.add_argument("--rag", action="store_true")
    parser.add_argument("--rag-dir", default="")
    parser.add_argument("--rag-top-k", type=int, default=5)
    parser.add_argument("--working-dir", default=str(_ROOT))
    parser.add_argument("--no-agent", action="store_true")
    parser.add_argument("--agent-backend", default="openai")
    parser.add_argument("--agent-model", default="")
    parser.add_argument("--agent-endpoint", default="")
    parser.add_argument("--agent-mode", default="debug")
    parser.add_argument("--agent-max-iterations", type=int, default=8)
    parser.add_argument("--improve-command", action="append", default=[])
    parser.add_argument("--train-command", action="append", default=[])
    parser.add_argument("--test-target", action="append", default=[])
    parser.add_argument("--command-timeout", type=int, default=900)
    parser.add_argument("--eval-timeout", type=int, default=0,
                        help="Overall limit for one eval run in seconds (0 = none; "
                             "each question is bounded by --timeout)")
    args = parser.parse_args(argv)

    if args.max_cycles < 1:
        parser.error("--max-cycles must be >= 1")
    if args.patience < 1:
        parser.error("--patience must be >= 1")

    return IterationConfig(
        model=args.model,
        endpoint=args.endpoint,
        provider=args.provider,
        eval_backend=args.eval_backend,
        eval_set=args.eval_set,
        output_root=args.output_root,
        max_cycles=args.max_cycles,
        patience=args.patience,
        min_delta=args.min_delta,
        regression_tolerance=args.regression_tolerance,
        allow_regression_retry=args.allow_regression_retry,
        target_score=args.target_score,
        score_metric=args.score_metric,
        max_eval_questions=args.max_eval_questions,
        categories=args.category,
        timeout_s=args.timeout,
        temperature=args.temperature,
        budget_usd=args.budget,
        rag=args.rag,
        rag_dir=args.rag_dir,
        rag_top_k=args.rag_top_k,
        working_dir=args.working_dir,
        no_agent=args.no_agent,
        agent_backend=args.agent_backend,
        agent_model=args.agent_model,
        agent_endpoint=args.agent_endpoint,
        agent_mode=args.agent_mode,
        agent_max_iterations=args.agent_max_iterations,
        improve_commands=args.improve_command,
        train_commands=args.train_command,
        test_targets=args.test_target,
        command_timeout_s=args.command_timeout,
        eval_timeout_s=args.eval_timeout,
    )


def _resolve_model_server(config: IterationConfig) -> IterationConfig:
    """Decide which server this run uses.  Call from main() only.

    * an endpoint (flag or JCODER_ITERATE_ENDPOINT): that server, as before;
    * otherwise the provider layer.  A ProviderError -- unusable profile,
      missing key, JCoder detached -- is printed and the run exits 2; it
      never falls back to a hardcoded server;
    * provider "legacy": the old defaults.
    """
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from scripts.provider_cli import resolve_provider_or_exit, stop_if_detached

    if config.endpoint:
        if not config.provider and os.environ.get("JCODER_ITERATE_ENDPOINT", "") == config.endpoint:
            # The endpoint came from the environment, not from a flag.
            stop_if_detached()
        config.model = config.model or LEGACY_MODEL
        return config
    provider = resolve_provider_or_exit(config.provider or None)
    if provider is None:
        config.model = config.model or LEGACY_MODEL
        config.endpoint = LEGACY_ENDPOINT
        return config
    print(f"[OK] Provider {provider.name}: {provider.base_url} "
          f"(model={config.model or provider.model})")
    return config


def main(argv: list[str] | None = None) -> None:
    _fix_stdout()
    config = _resolve_model_server(_parse_args(argv))
    run_self_iteration(config)


if __name__ == "__main__":
    main()
