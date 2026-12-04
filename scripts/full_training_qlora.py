# JCODER FULL QLORA TRAINING
# Fine-tunes Qwen3.6-27B on JCoder training corpus using QLoRA.
# Expected runtime: 6-8 hours on single RTX 3090.
# Run from anywhere: paths default to this repo (see DEFAULT_* below).
# Venv: <qlora venv>/Scripts/python.exe scripts/full_training_qlora.py
# Round 2 example:
#   <qlora venv>/Scripts/python.exe scripts/full_training_qlora.py `
#     --training-data data/training_targeted_round1_train_chatml.json `
#     --output-dir models/jcoder_qlora_round2_targeted `
#     --ollama-name jcoder-qwen27b-r2

from __future__ import annotations

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Keep an HF_HOME that is already set; otherwise use this box's shared cache
# (or $JCODER_HF_CACHE) only when it exists, else the Hugging Face default.
_HF_CACHE = os.environ.get("JCODER_HF_CACHE", r"C:\hybridrag_cache\huggingface")
if "HF_HOME" not in os.environ and os.path.isdir(_HF_CACHE):
    os.environ["HF_HOME"] = _HF_CACHE
os.environ["TORCHDYNAMO_DISABLE"] = "1"

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def query_gpus() -> list[tuple[int, int, int, int, int]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    result.check_returncode()
    gpus = []
    for line in result.stdout.strip().splitlines():
        if not line.strip():
            continue
        idx, mem_used, mem_total, util, temp = [int(part.strip()) for part in line.split(",")]
        gpus.append((idx, mem_used, mem_total, util, temp))
    if not gpus:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return gpus


def print_gpu_table(gpus: list[tuple[int, int, int, int, int]], selected: int | None = None) -> None:
    print("GPU state:")
    for idx, mem_used, mem_total, util, temp in gpus:
        marker = " <-- selected" if selected == idx else ""
        print(
            f"  GPU {idx}: {mem_used}/{mem_total} MiB, "
            f"{util}% util, {temp}C{marker}"
        )


def pick_best_gpu() -> int:
    try:
        gpus = query_gpus()
        best = min(gpus, key=lambda g: (g[1], g[3], g[4]))
        print("GPU selection: lowest VRAM, then lowest utilization, then coolest temp.")
        print_gpu_table(gpus, selected=best[0])
        return best[0]
    except Exception as e:
        print(f"nvidia-smi failed ({e}), defaulting to GPU 0")
        return 0


# Repo-relative defaults (not cwd-relative, not machine paths).  The base
# model can also be set with JCODER_QLORA_BASE_MODEL.
_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_NAME = os.environ.get("JCODER_QLORA_BASE_MODEL", "unsloth/Qwen3.6-27B")
DEFAULT_OUTPUT_DIR = _ROOT / "models" / "jcoder_qlora"
DEFAULT_TRAINING_DATA = Path(os.environ.get("JCODER_DATA", _ROOT / "data")) / "training_chatml.json"


def pick_gguf(gguf_files: list) -> Path:
    """The quantised GGUF to hand to Ollama.

    The export directory can also hold an unquantised intermediate (F16/BF16);
    glob order is arbitrary, so prefer the file whose name says Q4_K_M and
    fall back to the first name in sorted order.
    """
    ordered = sorted(gguf_files, key=lambda p: Path(p).name.lower())
    for path in ordered:
        if "q4_k_m" in Path(path).name.lower():
            return Path(path)
    return Path(ordered[0])


def modelfile_from_target(gguf_path: Path, modelfile_path: Path) -> str:
    """FROM target for the Modelfile, relative to the Modelfile's directory.

    Ollama resolves a relative FROM against the Modelfile's location, so the
    output directory can be moved or copied to another machine.  An absolute
    path is used only when the GGUF is on a different drive.
    """
    try:
        rel = os.path.relpath(str(gguf_path), str(Path(modelfile_path).parent))
    except ValueError:
        return str(Path(gguf_path).resolve())
    return "./" + rel.replace(os.sep, "/")


def step_banner(step_num: int, title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"STEP {step_num}: {title}")
    print(f"{'=' * 60}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full QLoRA training for JCoder/Qwen3.6-27B")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--training-data", type=Path, default=DEFAULT_TRAINING_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--ollama-name", default="jcoder-qwen27b")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-examples", type=int, default=0, help="Limit training rows for smoke tests (0=all)")
    parser.add_argument("--max-steps", type=int, default=0, help="Force a short run for smoke tests (0=epoch-based)")
    parser.add_argument("--smoke-test", action="store_true", help="Run a 2-example, 1-step training canary; skips export/Ollama")
    parser.add_argument(
        "--gpu",
        default="auto",
        help="Physical GPU index to dedicate to training, or 'auto' for lowest VRAM/utilization/coolest.",
    )
    parser.add_argument(
        "--max-preload-vram-mib",
        type=int,
        default=2048,
        help="Abort if the selected physical GPU has more than this much VRAM used before training.",
    )
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-ollama-create", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        if args.output_dir == DEFAULT_OUTPUT_DIR:
            args.output_dir = _ROOT / "models" / "jcoder_qlora_smoke"
        if args.max_examples <= 0:
            args.max_examples = 2
        if args.max_steps <= 0:
            args.max_steps = 1
        args.epochs = 1
        args.skip_export = True
        args.skip_ollama_create = True
    return args


def main() -> None:
    args = parse_args()
    if args.gpu == "auto":
        training_gpu = pick_best_gpu()
    else:
        try:
            training_gpu = int(args.gpu)
        except ValueError:
            print(f"FATAL: --gpu must be an integer GPU index or 'auto', got {args.gpu!r}")
            sys.exit(2)
        print(f"Training pinned to physical GPU {training_gpu}")
        try:
            print_gpu_table(query_gpus(), selected=training_gpu)
        except Exception as e:
            print(f"WARNING: could not query GPU state: {e}")

    try:
        gpu_state = {idx: (mem_used, mem_total, util, temp) for idx, mem_used, mem_total, util, temp in query_gpus()}
        if training_gpu in gpu_state:
            mem_used, mem_total, util, temp = gpu_state[training_gpu]
            if mem_used > args.max_preload_vram_mib:
                print(
                    f"FATAL: selected GPU {training_gpu} is still busy "
                    f"({mem_used}/{mem_total} MiB, {util}% util, {temp}C). "
                    f"Unload Ollama/JCoder first or choose another GPU. "
                    f"Threshold: {args.max_preload_vram_mib} MiB."
                )
                sys.exit(1)
    except Exception as e:
        print(f"WARNING: could not enforce preload VRAM guard: {e}")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(training_gpu)
    print(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

    # Windows DLL preload fix: import compiled CUDA extensions before Unsloth.
    # This must happen after CUDA_VISIBLE_DEVICES is set so only one GPU is visible.
    import datasets, torch, triton, bitsandbytes, xformers  # noqa: F401

    t0 = time.time()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.training_data.exists():
        print(f"FATAL: Training data not found at {args.training_data}")
        print("Run: python scripts/prepare_training_data.py")
        sys.exit(1)

    from datasets import load_dataset
    train_dataset = load_dataset("json", data_files=str(args.training_data), split="train")
    if args.max_examples > 0:
        train_dataset = train_dataset.select(range(min(args.max_examples, len(train_dataset))))
    print(f"Training examples: {len(train_dataset)}")
    print(f"Training data: {args.training_data}")
    print(f"Output dir: {output_dir}")
    print(f"Ollama name: {args.ollama_name}")
    if args.smoke_test:
        print("Smoke test mode: 2-example/1-step canary, export and Ollama import disabled.")

    # ------------------------------------------------------------------
    step_banner(1, "Verify CUDA")
    # ------------------------------------------------------------------
    if not torch.cuda.is_available():
        print("FATAL: CUDA not available.")
        sys.exit(1)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    # ------------------------------------------------------------------
    step_banner(2, "Load model in 4-bit")
    # ------------------------------------------------------------------
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )
    vram_after_load = torch.cuda.memory_allocated(0) / 1e9
    print(f"VRAM after model load: {vram_after_load:.1f} GB")

    # ------------------------------------------------------------------
    step_banner(3, f"Configure LoRA (rank={args.lora_rank}, production)")
    # ------------------------------------------------------------------
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    # ------------------------------------------------------------------
    step_banner(4, f"Train — {len(train_dataset)} examples, {args.epochs:g} epochs")
    # ------------------------------------------------------------------
    from trl import SFTTrainer, SFTConfig
    from unsloth.chat_templates import get_chat_template
    from unsloth import is_bfloat16_supported

    tokenizer = get_chat_template(tokenizer, chat_template="chatml")

    def formatting_func(examples):
        convos = examples["messages"]
        texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False) for c in convos]
        return {"text": texts}

    train_dataset = train_dataset.map(formatting_func, batched=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            output_dir=str(output_dir / "checkpoints"),
            max_seq_length=args.max_seq_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps if args.max_steps > 0 else -1,
            learning_rate=args.learning_rate,
            bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(),
            logging_steps=5,
            save_steps=50,
            save_total_limit=3,
            optim="adamw_8bit",
            seed=42,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            report_to="none",
            assistant_only_loss=False,
        ),
    )

    print(f"Starting training at {time.strftime('%H:%M:%S')}...")
    stats = trainer.train()
    vram_peak = torch.cuda.max_memory_allocated(0) / 1e9
    print(f"Training complete at {time.strftime('%H:%M:%S')}")
    print(f"  Final loss: {stats.training_loss:.4f}")
    print(f"  Peak VRAM: {vram_peak:.1f} GB")
    print(f"  Total steps: {stats.global_step}")

    # Save the trained adapter before anything else can fail.  The GGUF export
    # below needs llama.cpp tooling and tens of GB of free disk; when it
    # failed, hours of training survived only as intermediate checkpoints.
    adapter_dir = output_dir / "lora_adapter"
    adapter_saved = False
    try:
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        adapter_saved = True
        print(f"LoRA adapter saved: {adapter_dir}")
    except Exception as e:
        print(f"WARNING: could not save the LoRA adapter to {adapter_dir}: {e}")

    report = {
        "model_name": args.model_name,
        "training_data": str(args.training_data),
        "output_dir": str(output_dir),
        "ollama_name": args.ollama_name,
        "gpu": gpu_name,
        "training_examples": len(train_dataset),
        "epochs": args.epochs,
        "lora_rank": args.lora_rank,
        "max_seq_length": args.max_seq_length,
        "learning_rate": args.learning_rate,
        "smoke_test": args.smoke_test,
        "max_examples": args.max_examples,
        "max_steps": args.max_steps,
        "skip_export": args.skip_export,
        "final_loss": round(stats.training_loss, 4),
        "total_steps": stats.global_step,
        "vram_load_gb": round(vram_after_load, 2),
        "vram_peak_gb": round(vram_peak, 2),
        "adapter_dir": str(adapter_dir) if adapter_saved else None,
        "gguf_size_gb": None,
        "export_error": "",
        "ollama_created": None,  # None = not attempted
        "elapsed_hours": round((time.time() - t0) / 3600, 2),
    }
    report_path = output_dir / "training_report.json"

    def write_report() -> None:
        report["elapsed_hours"] = round((time.time() - t0) / 3600, 2)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Written now and again at the end: a crash during export must not lose
    # the record of the training run.
    write_report()

    gguf_files = []
    gguf_size = None
    if args.skip_export:
        # ------------------------------------------------------------------
        step_banner(5, "Skip GGUF export")
        # ------------------------------------------------------------------
        print("Skipping GGUF export and Ollama import by request.")
    else:
        # ------------------------------------------------------------------
        step_banner(5, "Export to GGUF Q4_K_M")
        # ------------------------------------------------------------------
        gguf_dir = output_dir / "gguf"
        print(f"Saving to {gguf_dir} ...")
        try:
            model.save_pretrained_gguf(
                str(gguf_dir),
                tokenizer,
                quantization_method="q4_k_m",
            )
            gguf_files = list(gguf_dir.glob("*.gguf"))
        except Exception as e:
            report["export_error"] = f"{type(e).__name__}: {e}"
            print(f"WARNING: GGUF export failed: {report['export_error']}")
            if adapter_saved:
                print(f"         The trained adapter is in {adapter_dir}; "
                      f"export can be retried from it.")
        if report["export_error"]:
            pass
        elif not gguf_files:
            report["export_error"] = "no GGUF file produced"
            print("WARNING: No GGUF file produced. Training results saved as LoRA only.")
        else:
            gguf_path = pick_gguf(gguf_files)
            gguf_size = gguf_path.stat().st_size / 1e9
            report["gguf_size_gb"] = round(gguf_size, 2)
            print(f"GGUF: {gguf_path.name} ({gguf_size:.1f} GB)")

            # ------------------------------------------------------------------
            step_banner(6, "Import to Ollama")
            # ------------------------------------------------------------------
            modelfile_path = output_dir / "Modelfile"
            modelfile_content = (
                f"FROM {modelfile_from_target(gguf_path, modelfile_path)}\n"
                "TEMPLATE {{ .Prompt }}\n"
                "RENDERER qwen3.5\n"
                "PARSER qwen3.5\n"
                "PARAMETER num_ctx 131072\n"
                "PARAMETER temperature 0\n"
                "PARAMETER repeat_penalty 1\n"
                "PARAMETER top_k 20\n"
                "PARAMETER top_p 0.95\n"
                "PARAMETER min_p 0\n"
                "PARAMETER presence_penalty 1.5\n"
                'PARAMETER stop "<|im_end|>"\n'
                'PARAMETER stop "<|endoftext|>"\n'
                'SYSTEM "You are JCoder, a Python coding assistant specialized in RAG systems."\n'
            )
            modelfile_path.write_text(modelfile_content, encoding="utf-8")

            if args.skip_ollama_create:
                print(f"Skipping ollama create. Modelfile: {modelfile_path}")
            else:
                print(f"Running: ollama create {args.ollama_name} ...")
                try:
                    result = subprocess.run(
                        ["ollama", "create", args.ollama_name, "-f", str(modelfile_path.resolve())],
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        timeout=600, cwd=str(modelfile_path.resolve().parent),
                    )
                except (OSError, subprocess.TimeoutExpired) as e:
                    # e.g. ollama is not installed / not on PATH on this machine
                    report["ollama_created"] = False
                    print(f"WARNING: could not run 'ollama create': {type(e).__name__}: {e}")
                    print(f"         Import it yourself from {modelfile_path} "
                          f"(or load {gguf_path} in another GGUF server).")
                else:
                    report["ollama_created"] = result.returncode == 0
                    if result.returncode != 0:
                        print(f"WARNING: ollama create failed:\n{result.stderr}")
                    else:
                        print(f"Ollama: {(result.stdout or '').strip()}")

    # ------------------------------------------------------------------
    elapsed = time.time() - t0
    step_banner(0, f"TRAINING COMPLETE — {elapsed/3600:.1f} hours")
    # ------------------------------------------------------------------
    write_report()
    print(f"\nReport: {report_path}")
    print(json.dumps(report, indent=2))

    if report["export_error"] or report["ollama_created"] is False:
        # Training succeeded but the model was not exported/registered: a
        # caller (e.g. an eval step) must not go on to test a stale model.
        sys.exit(3)


if __name__ == "__main__":
    main()
