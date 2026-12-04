"""
Agent Memory
------------
Personal RAG for the JCoder agent -- stores and retrieves learned knowledge.

Non-programmer explanation:
Every time the agent completes a task, it can store what it learned.
Later, when it faces a similar task, it searches its own memory for
relevant past knowledge. Automatic task results require an identified host
pass; manual notes remain unverified reference. This is like an engineer's personal notebook,
except it's searchable by meaning (vectors) and by keywords (FTS5).

Works in two modes:
  - Full mode: vector + keyword hybrid search (requires embedding server)
  - Fallback mode: keyword-only search (works offline without any server)

Newer knowledge is favoured (core/recency.py): a search scales each hit's
match by how recently it was learned or last confirmed, so a fresh finding
comes before an equally good old one -- and a clearly better old one still
comes first.  ``recent(since=...)`` lists what was learned since a time.
"""

import json
import logging
import os
import shutil
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from agent.core import AgentResult
from core import recency as _recency
from core.config import StorageConfig
from core.embedding_engine import EmbeddingEngine
from core.index_engine import IndexEngine
from agent.memory_recency import (
    entry_time as _entry_time,
    newest_first_per_task as _newest_first_per_task,
    recent_entries,
)
from core.learning_recency import RecencyPolicy, describe_time, is_since
from core.outcome_verification import OutcomeEvidence, load_stored_evidence, verified_reward

log = logging.getLogger(__name__)

@dataclass
class MemoryEntry:
    """A single piece of learned knowledge."""
    id: str
    content: str
    source_task: str
    tags: List[str]
    confidence: float
    timestamp: str
    tokens_used: int
    verification: OutcomeEvidence = field(default_factory=OutcomeEvidence)
    source_tasks: List[str] = field(default_factory=list)


class AgentMemory:
    """The agent's personal RAG -- stores and retrieves its own learned knowledge.

    Operates in two modes:
      - Full hybrid (embedding_engine provided): FAISS vectors + FTS5 keywords
      - FTS5-only (no embedding_engine): keyword search only, no server needed
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine = None,
        index_dir: str = "data/indexes",
        index_name: str = "agent_memory",
        dimension: int = 768,
        knowledge_dir: str = "data/agent_knowledge",
        recency_half_life_days: float = _recency.DEFAULT_HALF_LIFE_DAYS,
        recency_strength: float = _recency.DEFAULT_STRENGTH,
        recency_floor: float = _recency.DEFAULT_FLOOR,
    ):
        self._embedder = embedding_engine
        self._index_name = index_name
        self._knowledge_dir = knowledge_dir
        self._sparse_only = embedding_engine is None
        # Recency is a bias on the search ranking, never a filter
        # (strength 0 = off).  The agent sets it from agent.yaml through
        # ``recency = RecencyPolicy(...)`` after the memory is built.
        self.recency = RecencyPolicy(
            recency_half_life_days, recency_strength, recency_floor)

        storage = StorageConfig(data_dir=os.path.dirname(index_dir), index_dir=index_dir)
        self._index = IndexEngine(
            dimension=dimension,
            storage=storage,
            sparse_only=self._sparse_only,
        )

        os.makedirs(knowledge_dir, exist_ok=True)
        os.makedirs(index_dir, exist_ok=True)

        # Load existing index if present
        faiss_path = os.path.join(index_dir, index_name + ".faiss")
        meta_path = os.path.join(index_dir, index_name + ".meta.json")
        if not self._sparse_only and os.path.exists(faiss_path) and os.path.exists(meta_path):
            try:
                self._index.load(index_name)
                log.info("[OK] Loaded agent memory: %d entries", self._index.count)
            except Exception as exc:
                log.warning("[WARN] Failed to load agent memory index: %s", exc)
        elif self._sparse_only and os.path.exists(meta_path):
            # FTS5-only: load metadata and rebuild keyword index
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if not isinstance(loaded, list):
                    raise ValueError("memory metadata is not a JSON list")
                self._index.metadata = loaded
                self._index._db_path = os.path.join(index_dir, index_name + ".fts5.db")
                self._index._build_fts5()
                log.info("[OK] Loaded agent memory (FTS5-only): %d entries", self._index.count)
            except ValueError as exc:
                # Unreadable metadata: keep a copy, because the next save
                # writes the (now empty) memory over this file.
                backup = f"{meta_path}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}"
                try:
                    shutil.copy2(meta_path, backup)
                    log.warning("[WARN] Corrupt agent memory (%s); copy kept at %s",
                                exc, backup)
                except OSError:
                    log.warning("[WARN] Failed to load FTS5 memory: %s", exc)
            except Exception as exc:
                log.warning("[WARN] Failed to load FTS5 memory: %s", exc)

    def ingest(
        self,
        content: str,
        source_task: str,
        tags: List[str] = None,
        confidence: float = 1.0,
        tokens_used: int = 0,
        verification: Optional[OutcomeEvidence] = None,
    ) -> MemoryEntry:
        """Add reference material; optional typed evidence records host check scope."""
        if not content or not content.strip():
            raise ValueError("Cannot ingest empty content")
        if verification is not None and not isinstance(verification, OutcomeEvidence):
            raise TypeError("verification must be typed host OutcomeEvidence")
        evidence = verification or OutcomeEvidence()

        # Cosine similarity cannot establish equivalence: changed numbers or
        # negations can have almost identical vectors. Confirm only exact text
        # with the same evidence; a checked task also needs the same scope.
        stripped = content.strip()
        for existing in self._index.metadata:
            stored = load_stored_evidence(existing.get("verification"))
            same_scope = evidence.reward is None or existing.get("source_task") == source_task
            if existing.get("content", "") == stripped and stored == evidence and same_scope:
                self._confirm(existing, source_task)
                return self._entry_from_metadata(existing)

        entry = MemoryEntry(
            id=str(uuid.uuid4()),
            content=content.strip(),
            source_task=source_task,
            tags=tags or [],
            confidence=confidence,
            timestamp=datetime.now(timezone.utc).isoformat(),
            tokens_used=tokens_used,
            verification=evidence,
            source_tasks=[source_task],
        )

        meta = asdict(entry)

        if self._embedder is not None:
            vec = self._embedder.embed_single(content)
            self._index.add_vectors(vec.reshape(1, -1), [meta])
        else:
            self._index.metadata.append(meta)

        # Save index to disk
        self._save()

        # Write human-readable .md backup
        self._write_md(entry)

        log.info("[OK] Ingested memory %s (%d chars, tags=%s)", entry.id[:8], len(content), entry.tags)
        return entry

    def ingest_task_result(self, task: str, result: AgentResult) -> Optional[MemoryEntry]:
        """Auto-ingest an agent task result into memory.

        Only ingests host-verified passing results. Builds content from the task
        description, result summary, and key tool steps.
        """
        if verified_reward(getattr(result, "verification", None)) != 1.0:
            return None
        if not result.summary or not result.summary.strip():
            return None

        # Build structured content
        lines = [f"Task: {task}", "", f"Result: {result.summary}"]
        if result.steps:
            lines.append("")
            lines.append("Key steps:")
            for step in result.steps:
                status = "OK" if step.tool_success else "FAIL"
                lines.append(f"  - [{status}] {step.tool_name} ({step.elapsed_s:.1f}s)")

        content = "\n".join(lines)

        # Extract tags from tool names and task text
        tags = _extract_tags(task, result)
        tokens_used = result.total_input_tokens + result.total_output_tokens

        return self.ingest(
            content=content,
            source_task=task,
            tags=tags,
            confidence=1.0,
            tokens_used=tokens_used,
            verification=result.verification,
        )

    def search(self, query: str, top_k: int = 5, since: Any = None,
               now: Optional[float] = None, verified_only: bool = False) -> List[Dict]:
        """Search the agent's memory for relevant past knowledge.

        Returns list of dicts with keys:
          id, content, source_task, tags, confidence, score, timestamp,
          relevance, learned, superseded

        ``relevance`` is the match alone; ``score`` is the match scaled by
        recency and is what the results are ordered by.  ``timestamp`` is
        when the entry was learned or last confirmed and ``learned`` the
        same as a readable date.  Entries about the same task come newest
        first, the older ones marked ``superseded``.  ``since`` (epoch
        seconds or ISO time) keeps only entries from that time on.
        """
        if self._index.count == 0 or top_k <= 0:
            return []

        # More than asked for: recency can lift a hit from further down
        # the match ranking into the returned ones.
        pool = top_k if not self.recency.enabled else max(top_k * 4, 20)
        if self._embedder is not None:
            query_vec = self._embedder.embed_single(query)
            raw = self._index.hybrid_search(query_vec, query, k=pool)
        else:
            raw = self._index.search_keywords(query, k=pool)

        results = []
        for item in raw:
            if self._embedder is not None:
                score, meta = item  # hybrid_search returns (score, meta_dict)
            else:
                idx, score = item  # search_keywords returns (idx, score)
                if not 0 <= idx < len(self._index.metadata):
                    log.warning(
                        "[WARN] Ignoring stale memory hit idx=%s (metadata=%d)",
                        idx,
                        len(self._index.metadata),
                    )
                    continue
                meta = self._index.metadata[idx]

            stamp = _entry_time(meta)
            if not is_since(stamp, since):
                continue
            evidence = load_stored_evidence(meta.get("verification"))
            if verified_only and evidence.reward is None:
                continue
            results.append({
                "id": meta.get("id", ""),
                "content": meta.get("content", ""),
                "source_task": meta.get("source_task", ""),
                "tags": meta.get("tags", []),
                "confidence": meta.get("confidence", 1.0),
                "verification": evidence.to_dict(),
                "source_tasks": meta.get("source_tasks") or [meta.get("source_task", "")],
                "relevance": score,
                "score": self.recency.blend(score, stamp, now),
                "timestamp": stamp or "",
                "learned": describe_time(stamp, now),
                "superseded": False,
            })
        # Stable: hits the blend cannot separate keep the match order.
        results.sort(key=lambda r: r["score"], reverse=True)
        return _newest_first_per_task(results)[:top_k]

    def recent(self, since: Any = None, limit: int = 10,
               verified_only: bool = False) -> List[Dict]:
        """What was learned (or confirmed) lately, newest first.

        ``since`` (epoch seconds or ISO time) keeps only entries from that
        time on -- what is new since the last cycle.  Same keys as
        ``search`` without the scores.
        """
        return recent_entries(self._index.metadata, since, limit, verified_only=verified_only)

    def forget(self, entry_id: str) -> bool:
        """Remove a specific memory entry by ID.

        Rebuilds the index without the entry. Returns True if found and removed.
        """
        idx_to_remove = None
        for i, m in enumerate(self._index.metadata):
            if m.get("id") == entry_id:
                idx_to_remove = i
                break
        if idx_to_remove is None:
            return False

        # Remove metadata entry
        self._index.metadata.pop(idx_to_remove)

        # Rebuild FAISS index if we have embeddings
        if self._embedder is not None and self._index.count > 0:
            # Re-embed all remaining entries
            texts = [m.get("content", "") for m in self._index.metadata]
            vectors = self._embedder.embed(texts)
            # Reset FAISS index
            self._index.index.reset()
            self._index.index.add(vectors)

        self._save()

        # Delete .md backup file
        md_path = os.path.join(self._knowledge_dir, f"{entry_id}.md")
        if os.path.exists(md_path):
            os.remove(md_path)

        log.info("[OK] Forgot memory %s", entry_id[:8])
        return True

    def stats(self) -> Dict:
        """Return memory statistics."""
        entries = self._index.metadata
        total_tokens = sum(m.get("tokens_used", 0) for m in entries)
        all_tags = set()
        for m in entries:
            all_tags.update(m.get("tags", []))

        timestamps = [m.get("timestamp", "") for m in entries if m.get("timestamp")]
        oldest = min(timestamps) if timestamps else None
        newest = max(timestamps) if timestamps else None

        return {
            "total_entries": len(entries),
            "total_tokens_used": total_tokens,
            "topics": sorted(all_tags),
            "oldest": oldest,
            "newest": newest,
            "mode": "hybrid" if self._embedder else "fts5_only",
        }

    def export_knowledge(self, output_path: str):
        """Export all knowledge to a single markdown file for human review."""
        lines = ["# Agent Knowledge Export", ""]
        for m in self._index.metadata:
            lines.append(f"## {m.get('source_task', 'Unknown task')}")
            lines.append(f"**ID:** {m.get('id', '?')}")
            lines.append(f"**Tags:** {', '.join(m.get('tags', []))}")
            lines.append(f"**Confidence:** {m.get('confidence', 1.0)}")
            lines.append(f"**Outcome:** {self._evidence_caption(load_stored_evidence(m.get('verification')))}")
            lines.append(f"**Timestamp:** {m.get('timestamp', '?')}")
            lines.append(f"**Tokens:** {m.get('tokens_used', 0)}")
            lines.append("")
            lines.append(m.get("content", ""))
            lines.append("")
            lines.append("---")
            lines.append("")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        log.info("[OK] Exported %d entries to %s", len(self._index.metadata), output_path)

    def close(self):
        """Release resources."""
        self._index.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    # -- Internal helpers --------------------------------------------------

    @staticmethod
    def _entry_from_metadata(meta: Dict) -> MemoryEntry:
        return MemoryEntry(
            id=meta.get("id", ""), content=meta.get("content", ""),
            source_task=meta.get("source_task", ""), tags=meta.get("tags", []),
            confidence=meta.get("confidence", 1.0), timestamp=meta.get("timestamp", ""),
            tokens_used=meta.get("tokens_used", 0),
            verification=load_stored_evidence(meta.get("verification")),
            source_tasks=list(meta.get("source_tasks") or [meta.get("source_task", "")]),
        )

    @staticmethod
    def _evidence_caption(evidence: OutcomeEvidence) -> str:
        if evidence.reward is None:
            return "unverified reference"
        return f"host-checked {evidence.verdict} ({evidence.verifier_id})"

    def _confirm(self, meta: Dict, source_task: str = "") -> None:
        """Note that a stored memory was just learned again.

        The entry keeps its original ``timestamp``; ``last_confirmed``
        takes the current time, and that is what recency goes by -- a
        lesson re-learned today is current, however long ago it was first
        written down.
        """
        meta["last_confirmed"] = datetime.now(timezone.utc).isoformat()
        origins = list(meta.get("source_tasks") or [meta.get("source_task", "")])
        if source_task and source_task not in origins:
            origins.append(source_task)
        meta["source_tasks"] = origins
        try:
            self._save()
        except Exception as exc:
            log.warning("[WARN] Could not save memory confirmation: %s", exc)

    def _save(self):
        """Persist index to disk."""
        if self._sparse_only:
            # FTS5-only: save metadata JSON and rebuild FTS5 DB
            idx_dir = self._index.storage.index_dir
            meta_path = os.path.join(idx_dir, self._index_name + ".meta.json")
            # Write beside the file, then swap: a crash mid-write must not
            # leave a truncated file that loads as "no memories".
            tmp_path = meta_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._index.metadata, f, ensure_ascii=False)
            os.replace(tmp_path, meta_path)
            self._index._db_path = os.path.join(idx_dir, self._index_name + ".fts5.db")
            self._index._build_fts5()
        else:
            self._index.save(self._index_name)

    def _write_md(self, entry: MemoryEntry):
        """Write a human-readable .md backup of an entry."""
        lines = [
            f"# {entry.source_task}",
            "",
            f"- **ID:** {entry.id}",
            f"- **Tags:** {', '.join(entry.tags)}",
            f"- **Confidence:** {entry.confidence}",
            f"- **Outcome:** {self._evidence_caption(entry.verification)}",
            f"- **Timestamp:** {entry.timestamp}",
            f"- **Tokens used:** {entry.tokens_used}",
            "",
            entry.content,
        ]
        path = os.path.join(self._knowledge_dir, f"{entry.id}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def _extract_tags(task: str, result: AgentResult) -> List[str]:
    """Extract topic tags from a task description and its result steps."""
    tags = set()

    # Tags from tool names used
    for step in result.steps:
        name = step.tool_name.lower()
        if "read" in name or "file" in name:
            tags.add("file_io")
        elif "write" in name or "edit" in name:
            tags.add("code_edit")
        elif "exec" in name or "bash" in name or "shell" in name:
            tags.add("execution")
        elif "search" in name or "grep" in name:
            tags.add("search")
        elif "test" in name:
            tags.add("testing")

    # Tags from task text keywords
    task_lower = task.lower()
    keyword_map = {
        "bug": "bugfix", "fix": "bugfix", "error": "bugfix",
        "test": "testing", "pytest": "testing", "assert": "testing",
        "refactor": "refactoring", "rename": "refactoring",
        "config": "configuration", "yaml": "configuration",
        "api": "api", "endpoint": "api", "server": "api",
        "index": "indexing", "embed": "indexing", "vector": "indexing",
        "search": "search", "retriev": "search", "query": "search",
    }
    for keyword, tag in keyword_map.items():
        if keyword in task_lower:
            tags.add(tag)

    return sorted(tags)
