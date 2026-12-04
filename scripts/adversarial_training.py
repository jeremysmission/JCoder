"""
Adversarial Self-Play Training Runner (Sprint 11)
--------------------------------------------------
Runs adversarial self-play games to discover system weaknesses:
  Game 1: Hardness escalation (progressively harder code questions)
  Game 2: Trick question detection (unanswerable/trap questions)
  Game 3: Ambiguity challenge (require clarification)

Failures feed back into experience replay + prompt evolution.

Usage:
    python scripts/adversarial_training.py                       # defaults
    python scripts/adversarial_training.py --rounds 10           # more rounds per game
    python scripts/adversarial_training.py --dry-run              # preview config
    python scripts/adversarial_training.py --game hardness        # single game only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def _fix_stdout():
    if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
        import io
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace")


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _data_path(relative: str) -> str:
    """Self-learning databases live under the JCoder data root (JCODER_HOME,
    else the checkout), where the CLI keeps them -- not under the cwd."""
    from core.paths import resolve_data_path
    return resolve_data_path(relative)


# play_session() runs all three games and has no selector; --game switches
# the generators of the other games off (a generator that returns None is
# skipped by play_session without counting as a failed round).
_GAME_GENERATORS = {
    "hardness": "_gen_hardness_challenge",
    "trick": "_gen_trick_challenge",
    "ambiguity": "_gen_ambiguity_challenge",
}


def _restrict_to_game(self_play, game: Optional[str]) -> None:
    """Make ``self_play.play_session`` run only ``game`` (None/"" = all)."""
    if not game:
        return
    if game not in _GAME_GENERATORS:
        raise ValueError(f"unknown game {game!r}; choose from {sorted(_GAME_GENERATORS)}")
    missing = [attr for attr in _GAME_GENERATORS.values() if not hasattr(self_play, attr)]
    if missing:
        raise RuntimeError(
            f"--game is not supported by this AdversarialSelfPlay (no {', '.join(missing)})")
    for name, attr in _GAME_GENERATORS.items():
        if name != game:
            setattr(self_play, attr, lambda chunk, difficulty: None)


def _seed_session(self_play, seed: Optional[int] = None) -> int:
    """Seed the session's chunk draw; returns the seed used.

    AdversarialSelfPlay defaults to seed 42, so every run of this script
    drew the same chunks in the same order.  Without ``--seed`` each run now
    gets its own (printed, so a session can be repeated).
    """
    if seed is None:
        seed = time.time_ns() % (2 ** 31)
    rng = getattr(self_play, "rng", None)
    if rng is not None:
        rng.seed(seed)
    return seed


def _pick_context(question: str, chunks: List[Dict[str, str]], k: int = 5) -> List[str]:
    """The ``k`` chunks sharing the most identifiers with the question.

    The stand-in verifier used to get ``chunks[:5]`` whatever was asked, so
    a question generated from any other chunk was answered without its code
    and counted as a weakness.  Ties keep index order.
    """
    import re
    words = set(re.findall(r"[a-z_][a-z0-9_]{2,}", question.lower()))
    overlap = [
        len(words & set(re.findall(r"[a-z_][a-z0-9_]{2,}", c["content"].lower())))
        for c in chunks
    ]
    best = sorted(range(len(chunks)), key=lambda i: -overlap[i])[:k]
    return [chunks[i]["content"][:500] for i in best]


def _default_index_dir() -> str:
    """Where the FTS5 indexes are: $JCODER_INDEX_DIR, else <data>/indexes."""
    return os.environ.get("JCODER_INDEX_DIR", "").strip() or _data_path("data/indexes")


def _load_code_chunks(
    index_dir: Optional[str] = None,
    max_chunks: int = 100,
) -> List[Dict[str, str]]:
    """Load code chunks from FTS5 indexes for adversarial question generation.

    Reads the first five ``*.fts5.db`` files of ``index_dir`` (default: the
    real index folder), opened read-only.  The text column of a JCoder index
    is ``search_content``; a plain ``content`` column is accepted too.

    (It used to look in ``data/`` instead of ``data/indexes`` and to select a
    ``content`` column that no JCoder index has, so it always returned
    nothing and every session ran on the two synthetic chunks below.)
    """
    import sqlite3
    chunks: List[Dict[str, str]] = []
    data_dir = Path(index_dir) if index_dir else Path(_default_index_dir())

    if not data_dir.is_dir():
        return []

    db_files = sorted(data_dir.glob("*.fts5.db"))[:5]
    # An even share for each index, so one large index does not supply all.
    per_db = max(1, -(-max_chunks // max(1, len(db_files))))
    for db_file in db_files:
        try:
            conn = sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)
        except Exception:
            continue
        try:
            tables = [r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()]
            taken = 0
            for table in tables:
                if table.startswith("sqlite_") or taken >= per_db:
                    continue
                try:
                    columns = [r[1] for r in conn.execute(f"PRAGMA table_info([{table}])")]
                    text_col = next((c for c in ("search_content", "content")
                                     if c in columns), None)
                    if text_col is None:
                        continue  # FTS5 shadow tables and anything else
                    source_col = "source_path" if "source_path" in columns else "NULL"
                    cur = conn.execute(
                        f"SELECT [{text_col}], {source_col} FROM [{table}] LIMIT ?",
                        (per_db - taken,),
                    )
                    for text, source in cur.fetchall():
                        if text and len(text) > 50:
                            chunks.append({
                                "content": text[:1500],
                                "source_path": source or f"{db_file.name}/{table}",
                            })
                            taken += 1
                except Exception:
                    continue
        except Exception:
            pass
        finally:
            conn.close()

    return chunks[:max_chunks]


def run_adversarial_training(
    rounds_per_game: int = 5,
    difficulty_start: float = 0.3,
    game_filter: Optional[str] = None,
    output_dir: str = "logs/adversarial_training",
    dry_run: bool = False,
    index_dir: Optional[str] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Run one adversarial self-play session.

    ``index_dir``: folder of ``*.fts5.db`` indexes to draw code chunks from
    (default: the real index folder).  ``seed``: repeat an earlier session's
    chunk draw (default: a new draw each run).
    """
    from core.runtime import Runtime
    from core.config import load_config
    from core.adversarial_self_play import AdversarialSelfPlay

    # A dry run talks to no model: do not resolve (and probe) a provider.
    config = load_config(resolve_provider=not dry_run)
    chunks = _load_code_chunks(index_dir)

    if not chunks:
        # Fallback: generate synthetic code chunks
        chunks = [
            {
                "content": (
                    "def process_items(items: list) -> list:\n"
                    "    result = []\n"
                    "    for item in items:\n"
                    "        if item.is_valid():\n"
                    "            result.append(item.transform())\n"
                    "    return result\n"
                ),
                "source_path": "core/processor.py",
            },
            {
                "content": (
                    "class DatabaseConnection:\n"
                    "    def __init__(self, url: str):\n"
                    "        self._url = url\n"
                    "        self._conn = None\n"
                    "    def connect(self):\n"
                    "        import sqlite3\n"
                    "        self._conn = sqlite3.connect(self._url)\n"
                    "    def close(self):\n"
                    "        if self._conn:\n"
                    "            self._conn.close()\n"
                ),
                "source_path": "core/database.py",
            },
        ]

    print(f"[OK] Loaded {len(chunks)} code chunks for adversarial generation")
    print(f"[OK] Rounds per game: {rounds_per_game}")
    print(f"[OK] Difficulty start: {difficulty_start}")
    if game_filter:
        print(f"[OK] Game filter: {game_filter}")

    if dry_run:
        print("[OK] Dry run -- exiting before self-play.")
        return {"dry_run": True, "chunks": len(chunks)}

    # JCoderConfig has no "model" attribute: the chat model is config.llm.
    runtime = Runtime(config.llm, timeout=120)

    # Build answer function using the runtime as a simple RAG proxy
    def answer_fn(question: str) -> str:
        return runtime.generate(
            question=question,
            context_chunks=_pick_context(question, chunks),
            temperature=0.1,
            max_tokens=256,
        )

    self_play = AdversarialSelfPlay(
        runtime=runtime,
        answer_fn=answer_fn,
        db_path=_data_path("_self_play/games.db"),
    )
    # --game used to be parsed and printed but never applied.
    _restrict_to_game(self_play, game_filter)
    print(f"[OK] Session seed: {_seed_session(self_play, seed)}")

    print(f"[OK] Starting adversarial session at {_timestamp()}")
    t0 = time.time()

    result = self_play.play_session(
        code_chunks=chunks,
        rounds_per_game=rounds_per_game,
        difficulty_start=difficulty_start,
    )

    elapsed = time.time() - t0

    # Save results
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    report = {
        "timestamp": _timestamp(),
        "total_challenges": result.total_challenges,
        "correct": result.correct,
        "accuracy": round(result.accuracy, 3),
        "weakness_report": result.weakness_report,
        "hardest_failures": result.hardest_failures,
        "failed_rounds": result.failed_rounds,
        "elapsed_s": round(elapsed, 1),
    }
    report_path = out_dir / f"adversarial_{ts}.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Feed failures into experience replay if available
    failure_count = _feed_failures_to_experience(result.hardest_failures)

    print(f"[OK] Adversarial session complete in {elapsed:.1f}s")
    print(f"[OK] Challenges: {result.total_challenges}, "
          f"Correct: {result.correct}, "
          f"Accuracy: {result.accuracy:.1%}")
    if result.weakness_report:
        print("[OK] Weakness report:")
        for mode, count in result.weakness_report.items():
            print(f"  {mode}: {count}")
    if result.hardest_failures:
        print(f"[OK] Top {len(result.hardest_failures)} hardest failures saved")
    if failure_count:
        print(f"[OK] Fed {failure_count} failures to experience replay")
    print(f"[OK] Report: {report_path}")

    # Historical weakness analysis (recent failures weigh more)
    analysis = self_play.weakness_analysis()
    if analysis.get("weaknesses"):
        print("[OK] Historical weaknesses:")
        for w in analysis["weaknesses"][:5]:
            seen = w.get("last_seen")
            last = (datetime.fromtimestamp(seen, timezone.utc).strftime(", last seen %Y-%m-%d")
                    if seen else "")
            print(f"  {w['game']}/{w['failure_mode']}: "
                  f"{w['count']} occurrences (avg conf: {w['avg_confidence']:.2f}{last})")

    # AdversarialSelfPlay has no close() (it opens a connection per call);
    # the HTTP client belongs to the runtime.
    runtime.close()
    return report


def _feed_failures_to_experience(
    failures: List[Dict[str, str]],
    db_path: Optional[str] = None,
    confidence: float = 0.1,
) -> int:
    """Offer adversarial failures to experience replay; returns how many it kept.

    Each record is the challenge ``question`` with its ``expected_behavior``
    as the answer (the keys core/adversarial_self_play.py puts in
    ``hardest_failures``).  The model's wrong answer is not stored: replay
    entries are shown to the model as examples to follow.

    This used to call ``ExperienceStore()`` without its required ``db_path``;
    the TypeError was swallowed and the function silently returned 0.  (It
    also counted a record as fed whether or not the store accepted it.)  The
    count is now what ``ExperienceStore.store`` accepted.  The store has its
    own quality gate (min_confidence, answer length, code-like content), so
    a low ``confidence`` record is rejected by design.
    """
    records = []
    for f in failures:
        cid = f.get("challenge_id", "")
        question = (f.get("question") or "").strip()
        expected = (f.get("expected_behavior") or "").strip()
        if cid and question and expected:
            records.append((cid, f.get("failure_mode", "unknown"), question, expected))
    if not records:
        return 0
    try:
        from core.experience_replay import ExperienceStore
    except ImportError:
        return 0

    stored = 0
    try:
        store = ExperienceStore(db_path or _data_path("_experience/agent_replay.db"))
        for cid, mode, question, expected in records:
            if store.store(
                exp_id=f"adversarial_{cid}",
                query=f"[ADVERSARIAL:{mode}] {question}",
                answer=expected,
                source_files=[],
                confidence=confidence,
            ):
                stored += 1
    except Exception as exc:
        print(f"[WARN] Experience replay not updated: {type(exc).__name__}: {exc}")
    if stored < len(records):
        print(f"[OK] Experience replay kept {stored} of {len(records)} failures "
              f"(the rest did not pass its quality gate)")
    return stored


def main(argv=None):
    _fix_stdout()
    parser = argparse.ArgumentParser(description="Adversarial self-play training")
    parser.add_argument(
        "--rounds", type=int, default=5,
        help="Rounds per game type (total challenges = rounds * 3)")
    parser.add_argument(
        "--difficulty", type=float, default=0.3,
        help="Starting difficulty (0.0-1.0)")
    parser.add_argument(
        "--game", default=None, choices=["hardness", "trick", "ambiguity"],
        help="Run only one game type")
    parser.add_argument(
        "--output-dir", default="logs/adversarial_training",
        help="Output directory for reports")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Preview config without running")
    parser.add_argument(
        "--index-dir", default=None,
        help="Folder of *.fts5.db indexes to take code chunks from "
             "(default: $JCODER_INDEX_DIR, else <data>/indexes)")
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Repeat an earlier session's chunk draw (default: new each run)")
    args = parser.parse_args(argv)

    try:
        run_adversarial_training(
            rounds_per_game=args.rounds,
            difficulty_start=args.difficulty,
            game_filter=args.game,
            output_dir=args.output_dir,
            dry_run=args.dry_run,
            index_dir=args.index_dir,
            seed=args.seed,
        )
    except Exception as exc:
        # A provider error (JCoder detached, an unusable profile) is the
        # message itself and exit status 2 -- never a traceback, never a
        # fallback server.
        from core.providers import ProviderError
        if isinstance(exc, ProviderError):
            from scripts.provider_cli import provider_error_exit
            provider_error_exit(exc)
        raise


if __name__ == "__main__":
    main()
