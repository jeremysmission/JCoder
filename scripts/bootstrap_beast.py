"""
BEAST Hardware Bootstrap Script
===============================
One-command setup for the BEAST machine (128 GB RAM, 48 GB VRAM).
Pulls models, validates GPU, runs initial eval smoke test.

This is an OLLAMA bootstrap: it pulls and validates Ollama models.  When the
active provider (config/providers.yaml, JCODER_PROVIDER, attach state) is
another kind of server -- Strata, vLLM, llama.cpp, an API -- there is nothing
to pull: the script says so, checks that the provider answers, runs the eval
smoke test through it and exits.  --ollama runs the Ollama setup regardless.

Usage:
    python scripts/bootstrap_beast.py              # full setup
    python scripts/bootstrap_beast.py --check-only # just validate
    python scripts/bootstrap_beast.py --skip-eval  # skip eval smoke test
    python scripts/bootstrap_beast.py --ollama     # Ollama setup whatever the provider

Environment:
    JCODER_BOOTSTRAP_MODEL   chat model to pull/validate/smoke-test (default phi4:14b-q4_K_M)
    JCODER_EMBED_MODEL       embedding model to pull (default nomic-embed-text)
    JCODER_OLLAMA_ENDPOINT   Ollama API used by the smoke eval (default http://localhost:11434)
"""
import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("bootstrap_beast")

try:
    import psutil as _psutil
except ImportError:
    _psutil = types.ModuleType("psutil")

    def _missing_virtual_memory():
        raise ImportError("psutil is not installed")

    _psutil.virtual_memory = _missing_virtual_memory
    sys.modules.setdefault("psutil", _psutil)

# The chat model this machine is set up for.  Everything below (pull,
# validate, smoke eval) uses this one name, so they cannot drift apart.
CHAT_MODEL = os.environ.get("JCODER_BOOTSTRAP_MODEL", "phi4:14b-q4_K_M")
EMBED_MODEL = os.environ.get("JCODER_EMBED_MODEL", "nomic-embed-text")
OLLAMA_ENDPOINT = os.environ.get("JCODER_OLLAMA_ENDPOINT", "http://localhost:11434")

# Models to pull on BEAST (all approved -- no restrictions for JCoder)
REQUIRED_MODELS: List[Dict[str, str]] = [
    {
        "name": CHAT_MODEL,
        "description": "Primary code/reasoning model (14B, Q4)",
        "min_vram_gb": 9,
    },
    {
        "name": EMBED_MODEL,
        "description": "Primary code/text embedder (768-dim, MoE upgrade)",
        "min_vram_gb": 1,
    },
]

OPTIONAL_MODELS: List[Dict[str, str]] = [
    {
        "name": "devstral:24b",
        "description": "Fallback code model (24B, Mistral)",
        "min_vram_gb": 14,
    },
    {
        "name": "mistral-nemo:12b",
        "description": "General-purpose fallback (12B, Mistral)",
        "min_vram_gb": 7,
    },
]

# Minimum hardware thresholds
MIN_RAM_GB = 64
MIN_VRAM_GB = 24
MIN_DISK_FREE_GB = 50


def _run(cmd: List[str], timeout: int = 300) -> Tuple[int, str, str]:
    """Run a subprocess and return (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            # Without an explicit encoding the output is decoded with the
            # ANSI code page; one undecodable byte (ollama prints UTF-8
            # progress bars) leaves stdout/stderr as None.
            encoding="utf-8", errors="replace",
        )
        return result.returncode, result.stdout or "", result.stderr or ""
    except subprocess.TimeoutExpired:
        return -1, "", "TIMEOUT"
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd[0]}"


# ---- GPU Detection ----

def detect_gpu() -> Dict:
    """Detect NVIDIA GPU using nvidia-smi."""
    info = {"available": False, "gpus": [], "total_vram_gb": 0.0}
    rc, stdout, stderr = _run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0:
        log.warning("nvidia-smi failed: %s", stderr.strip())
        return info
    for line in stdout.strip().split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        gpu = {
            "index": int(parts[0]),
            "name": parts[1],
            "total_mb": float(parts[2]),
            "free_mb": float(parts[3]),
            "driver": parts[4],
        }
        info["gpus"].append(gpu)
        info["total_vram_gb"] += gpu["total_mb"] / 1024
    info["available"] = len(info["gpus"]) > 0
    return info


def detect_ram() -> float:
    """Return total system RAM in GB."""
    try:
        return _psutil.virtual_memory().total / (1024 ** 3)
    except ImportError:
        pass
    # Fallback: read from /proc or wmic
    rc, stdout, _ = _run(["wmic", "computersystem", "get", "TotalPhysicalMemory"])
    if rc == 0:
        for line in stdout.strip().split("\n"):
            line = line.strip()
            if line.isdigit():
                return int(line) / (1024 ** 3)
    return 0.0


def detect_disk_free(path: str = ".") -> float:
    """Return free disk space in GB."""
    usage = shutil.disk_usage(path)
    return usage.free / (1024 ** 3)


# ---- Ollama ----

def check_ollama() -> bool:
    """Check if Ollama is running and responsive."""
    rc, stdout, _ = _run(["ollama", "list"])
    return rc == 0


def list_installed_models() -> List[str]:
    """Return list of installed Ollama model names."""
    rc, stdout, _ = _run(["ollama", "list"])
    if rc != 0:
        return []
    models = []
    for line in stdout.strip().split("\n")[1:]:  # skip header
        if line.strip():
            models.append(line.split()[0])
    return models


def pull_model(name: str) -> bool:
    """Pull a model via Ollama. Returns True on success."""
    print(f"  Pulling {name}...", flush=True)
    rc, stdout, stderr = _run(["ollama", "pull", name], timeout=1800)
    if rc == 0:
        print(f"  [OK] {name} pulled successfully")
        return True
    print(f"  [FAIL] {name}: {stderr.strip()[:200]}")
    return False


def validate_model(name: str) -> Tuple[bool, float]:
    """Generate a test response to validate model loads. Returns (ok, latency_s)."""
    t0 = time.time()
    rc, stdout, stderr = _run(
        ["ollama", "run", name, "Write a Python hello world in 1 line"],
        timeout=120,
    )
    elapsed = time.time() - t0
    if rc == 0 and len(stdout.strip()) > 5:
        return True, elapsed
    return False, elapsed


# ---- FAISS GPU ----

def check_faiss_gpu() -> bool:
    """Check if faiss-gpu is importable and can see GPUs."""
    try:
        code = (
            "import faiss; "
            "n = faiss.get_num_gpus(); "
            "print(f'faiss_gpus={n}')"
        )
        rc, stdout, _ = _run([sys.executable, "-c", code])
        if rc == 0 and "faiss_gpus=" in stdout:
            n = int(stdout.split("=")[1].strip())
            return n > 0
    except Exception:
        pass
    return False


# ---- Eval Smoke Test ----

def run_eval_smoke(max_questions: int = 10, model: str = "",
                   output_dir: Optional[Path] = None,
                   use_provider: bool = False) -> Optional[Dict]:
    """Run a quick eval smoke test (first N questions).

    The eval is run against the same model that was just pulled and
    validated, into its own directory with --no-resume, and the results are
    read back from that directory.  (It used to run run_eval_local's default
    model, resume whatever an earlier run had left behind, and then look for
    the results in a directory run_eval_local never writes to.)

    ``use_provider``: let run_eval_local use the active provider and its
    model instead of this script's Ollama model and endpoint.
    """
    root = Path(__file__).resolve().parent.parent
    eval_set = root / "evaluation" / "agent_eval_set_200.json"
    if not eval_set.exists():
        log.warning("Eval set not found: %s", eval_set)
        return None
    model = model or CHAT_MODEL
    output_dir = Path(output_dir) if output_dir else root / "evaluation" / "results_bootstrap_smoke"
    server = [] if use_provider else ["--model", model, "--endpoint", OLLAMA_ENDPOINT]
    try:
        rc, stdout, stderr = _run([
            sys.executable, str(root / "scripts" / "run_eval_local.py"),
            *server,
            "--max", str(max_questions),
            "--eval-set", str(eval_set),
            "--output-dir", str(output_dir),
            "--no-resume",
        ], timeout=600)
        if rc == 0:
            # Try to parse results
            results_path = output_dir / "eval_results.json"
            if results_path.exists():
                with open(results_path, "r", encoding="utf-8") as f:
                    results = json.load(f)
                passed = sum(1 for r in results if r.get("passed"))
                return {
                    "total": len(results),
                    "passed": passed,
                    "pass_rate": passed / len(results) if results else 0,
                }
        log.warning("Eval run failed: %s", stderr[:300])
    except Exception as exc:
        log.warning("Eval smoke test error: %s", exc)
    return None


# ---- Main ----

def bootstrap(check_only: bool = False, skip_eval: bool = False) -> bool:
    """Run the full BEAST bootstrap sequence. Returns True if ready."""
    print("=" * 60)
    print("  BEAST Hardware Bootstrap")
    print("=" * 60)
    print()
    ok = True

    # 1. Hardware detection
    print("[1/6] Detecting hardware...")
    gpu_info = detect_gpu()
    ram_gb = detect_ram()
    disk_gb = detect_disk_free()

    print(f"  RAM:  {ram_gb:.1f} GB (min: {MIN_RAM_GB} GB)")
    print(f"  VRAM: {gpu_info['total_vram_gb']:.1f} GB (min: {MIN_VRAM_GB} GB)")
    print(f"  Disk: {disk_gb:.1f} GB free (min: {MIN_DISK_FREE_GB} GB)")

    if gpu_info["available"]:
        for g in gpu_info["gpus"]:
            print(f"  GPU {g['index']}: {g['name']} ({g['total_mb']:.0f} MB, "
                  f"free {g['free_mb']:.0f} MB, driver {g['driver']})")
    else:
        print("  [WARN] No NVIDIA GPU detected")
        ok = False

    if ram_gb < MIN_RAM_GB:
        print(f"  [WARN] RAM below minimum ({ram_gb:.0f} < {MIN_RAM_GB})")
    if gpu_info["total_vram_gb"] < MIN_VRAM_GB:
        print(f"  [WARN] VRAM below minimum ({gpu_info['total_vram_gb']:.0f} < {MIN_VRAM_GB})")
    if disk_gb < MIN_DISK_FREE_GB:
        print(f"  [WARN] Disk space below minimum ({disk_gb:.0f} < {MIN_DISK_FREE_GB})")
        ok = False
    print()

    # 2. Ollama
    print("[2/6] Checking Ollama...")
    ollama_ok = check_ollama()
    if ollama_ok:
        installed = list_installed_models()
        print(f"  [OK] Ollama running, {len(installed)} model(s) installed")
        if installed:
            for m in installed[:10]:
                print(f"    - {m}")
    else:
        print("  [FAIL] Ollama not running or not installed")
        print("  Install: https://ollama.com/download")
        ok = False
    print()

    # 3. FAISS GPU
    print("[3/6] Checking FAISS GPU...")
    faiss_gpu = check_faiss_gpu()
    if faiss_gpu:
        print("  [OK] faiss-gpu available with GPU support")
    else:
        print("  [WARN] faiss-gpu not available (will use CPU fallback)")
        print("  Install: pip install faiss-gpu-cu12")
    print()

    if check_only:
        print("Check-only mode -- skipping model pulls and eval.")
        return ok

    # 4. Pull models
    print("[4/6] Pulling required models...")
    if not ollama_ok:
        print("  [SKIP] Ollama not available")
    else:
        installed = list_installed_models()
        for model in REQUIRED_MODELS:
            name = model["name"]
            if any(name in m for m in installed):
                print(f"  [OK] {name} already installed")
            else:
                pulled = pull_model(name)
                if not pulled:
                    ok = False

        print()
        print("  Optional models:")
        for model in OPTIONAL_MODELS:
            name = model["name"]
            if any(name in m for m in installed):
                print(f"  [OK] {name} already installed")
            else:
                pull_model(name)  # optional, don't fail on these
    print()

    # 5. Validate models
    print("[5/6] Validating model loading...")
    if not ollama_ok:
        print("  [SKIP] Ollama not available")
    else:
        for model in REQUIRED_MODELS:
            name = model["name"]
            loaded, latency = validate_model(name)
            if loaded:
                print(f"  [OK] {name}: loaded in {latency:.1f}s")
            else:
                print(f"  [FAIL] {name}: failed to load ({latency:.1f}s)")
                ok = False
    print()

    # 6. Eval smoke test
    if skip_eval:
        print("[6/6] Eval smoke test: SKIPPED")
    else:
        print("[6/6] Running eval smoke test (10 questions)...")
        result = run_eval_smoke(10)
        if result:
            rate = result["pass_rate"]
            status = "[OK]" if rate >= 0.5 else "[WARN]"
            print(f"  {status} {result['passed']}/{result['total']} passed "
                  f"({rate:.0%})")
        else:
            print("  [SKIP] Could not run eval (model or eval set unavailable)")
    print()

    # Summary
    print("=" * 60)
    if ok:
        print("  BEAST is READY")
        print()
        print("  Next steps:")
        print("  1. Run full eval: python scripts/run_eval_local.py --max 200")
        print("  2. Build indexes: python scripts/build_fts5_indexes.py")
        print("  3. Run learning: python scripts/learning_cycle.py")
        print("  4. Close loop:   python scripts/close_feedback_loop.py")
    else:
        print("  BEAST setup INCOMPLETE -- fix warnings above")
    print("=" * 60)
    return ok


def non_ollama_provider():
    """The active provider when it is not an Ollama server, else None.

    None also for an explicit provider "legacy" (the Ollama configuration
    this script was written for).  A ProviderError -- JCoder detached, no
    model server running, an unusable profile -- is printed and the script
    exits 2: Ollama is set up only when it is the server in use or is asked
    for with --ollama, never because nothing else answered.  Call from
    main() only: resolving a provider probes local ports.
    """
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from core.providers import ProviderError, resolve_provider
    from scripts.provider_cli import provider_error_exit

    try:
        provider = resolve_provider(None, resolve_model=False)
    except ProviderError as exc:
        if type(exc).__name__ == "NoModelServer":
            print("[INFO] Nothing was installed. To set up a local Ollama server "
                  "with this script: python scripts/bootstrap_beast.py --ollama",
                  flush=True)
        provider_error_exit(exc)
    if provider is None or getattr(provider, "kind", "") == "ollama":
        return None
    return provider


def provider_smoke(provider, check_only: bool = False, skip_eval: bool = False) -> bool:
    """What this script can do for a provider that is not Ollama.

    Says why nothing is pulled, asks the server for its model list and,
    unless told otherwise, runs the eval smoke test through the provider.
    """
    from core.providers import ProviderError, list_models

    print("=" * 60)
    print("  BEAST Hardware Bootstrap")
    print("=" * 60)
    print()
    print("[INFO] This script sets up a local Ollama server (it pulls and")
    print("       validates Ollama models). The active provider is")
    print(f"       {provider.name} ({provider.kind}) at {provider.base_url},")
    print("       so there is nothing to pull or to validate with `ollama`.")
    print("       Ollama setup anyway: python scripts/bootstrap_beast.py --ollama")
    print()
    print("[1/2] Checking the provider...")
    try:
        models = list_models(provider)
    except ProviderError as exc:
        print(f"  [FAIL] {exc}")
        return False
    shown = ", ".join(models[:6]) + (" ..." if len(models) > 6 else "")
    print(f"  [OK] {provider.name} answers; serving: {shown or '(no models listed)'}")
    print()
    print("[2/2] Eval smoke test (10 questions) through the provider...")
    if check_only or skip_eval:
        print("  [SKIP] Skipped by flag")
        return True
    result = run_eval_smoke(max_questions=10, use_provider=True)
    if result:
        rate = result["pass_rate"]
        status = "[OK]" if rate >= 0.5 else "[WARN]"
        print(f"  {status} {result['passed']}/{result['total']} passed ({rate:.0%})")
    else:
        print("  [SKIP] Could not run eval (model or eval set unavailable)")
    return True


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    ap = argparse.ArgumentParser(description="BEAST Hardware Bootstrap (Ollama)")
    ap.add_argument("--check-only", action="store_true",
                    help="Only check hardware, don't pull models")
    ap.add_argument("--skip-eval", action="store_true",
                    help="Skip the eval smoke test")
    ap.add_argument("--ollama", action="store_true",
                    help="Run the Ollama setup even when the active provider "
                         "is not an Ollama server")
    args = ap.parse_args(argv)
    if not args.ollama:
        provider = non_ollama_provider()
        if provider is not None:
            success = provider_smoke(provider, check_only=args.check_only,
                                     skip_eval=args.skip_eval)
            sys.exit(0 if success else 1)
    success = bootstrap(check_only=args.check_only, skip_eval=args.skip_eval)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
