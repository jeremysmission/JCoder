# CorpusForge_Dev/src\pipeline.py

## First Answer

VERDICT:
The `_embed_chunks` method mixes two different execution paths (small-batch in-memory vs large-batch memmap) inside one function. The large-batch path uses a temporary file that is created with `tempfile.mktemp` (a known race condition) and is not cleaned up on early stop or exception. Extract the large-batch path into `_embed_chunks_large` and use `tempfile.NamedTemporaryFile` with `delete=False` so cleanup is deterministic.

PATCH:
```diff
--- a/src/pipeline.py
+++ b/src/pipeline.py
@@ -1033,52 +1033,52 @@
         embed_start = time.time()
         if total <= sub_batch_size:
             texts = [c.get('enriched_text') or c['text'] for c in chunks]
             vectors = embedder.embed_batch(texts)
             self._enforce_embed_speed_gate(stats, batch_count=len(vectors), batch_elapsed=time.time() - embed_start, total_vectors=len(vectors))
         else:
-            import tempfile
-            mmap_path = Path(tempfile.mktemp(suffix='.dat', prefix='embed_'))
-            vectors_mmap = np.memmap(str(mmap_path), dtype=np.float16, mode='w+', shape=(total, dim))
-            offset = 0
-            for batch_start in range(0, total, sub_batch_size):
-                if self._check_stop(stats, f'Stop requested between embed sub-batches ({offset}/{total} chunks embedded). Packaging completed sub-batches.'):
-                    break
-                batch_end = min(batch_start + sub_batch_size, total)
-                batch_texts = [c.get('enriched_text') or c['text'] for c in chunks[batch_start:batch_end]]
-                batch_start_time = time.time()
-                batch_vectors = embedder.embed_batch(batch_texts)
-                batch_count = len(batch_vectors)
-                vectors_mmap[offset:offset + batch_count] = batch_vectors.astype(np.float16)
-                vectors_mmap.flush()
-                offset += batch_count
-                stats.vectors_created = offset
-                batch_elapsed = time.time() - batch_start_time
-                elapsed = time.time() - embed_start
-                rate = offset / max(elapsed, 0.01)
-                self._emit_stage('embed', offset, total, f'sub-batch {batch_start // sub_batch_size + 1} done, {rate:.0f} chunks/sec')
-                logger.info('Embed sub-batch %d-%d complete (%d/%d, %.0f chunks/sec)', batch_start, batch_end, offset, total, rate)
-                self._emit_stats(stats)
-                if self._enforce_embed_speed_gate(stats, batch_count=batch_count, batch_elapsed=batch_elapsed, total_vectors=offset):
-                    break
-            vectors = np.array(vectors_mmap[:offset], dtype=np.float16)
-            del vectors_mmap
-            try:
-                mmap_path.unlink()
-            except OSError:
-                pass
+            vectors = self._embed_chunks_large(chunks, embedder, stats, sub_batch_size, dim, embed_start)
         embed_elapsed = time.time() - embed_start
         stats.vectors_created = len(vectors)
         rate = stats.vectors_created / max(embed_elapsed, 0.01)
         self._emit_stage('embed', stats.vectors_created, total, f'{rate:.0f} chunks/sec')
         self._emit_stats(stats)
         return vectors

+    def _embed_chunks_large(self, chunks: list[dict], embedder: Embedder, stats: RunStats, sub_batch_size: int, dim: int, embed_start: float) -> np.ndarray:
+        import tempfile
+        tmp = tempfile.NamedTemporaryFile(suffix='.dat', prefix='embed_', delete=False)
+        tmp_path = Path(tmp.name)
+        tmp.close()
+        vectors_mmap = np.memmap(str(tmp_path), dtype=np.float16, mode='w+', shape=(len(chunks), dim))
+        offset = 0
+        try:
+            for batch_start in range(0, len(chunks), sub_batch_size):
+                if self._check_stop(stats, f'Stop requested between embed sub-batches ({offset}/{len(chunks)} chunks embedded). Packaging completed sub-batches.'):
+                    break
+                batch_end = min(batch_start + sub_batch_size, len(chunks))
+                batch_texts = [c.get('enriched_text') or c['text'] for c in chunks[batch_start:batch_end]]
+                batch_start_time = time.time()
+                batch_vectors = embedder.embed_batch(batch_texts)
+                batch_count = len(batch_vectors)
+                vectors_mmap[offset:offset + batch_count] = batch_vectors.astype(np.float16)
+                vectors_mmap.flush()
+                offset += batch_count
+                stats.vectors_created = offset
+                batch_elapsed = time.time() - batch_start_time
+                elapsed = time.time() - embed_start
+                rate = offset / max(elapsed, 0.01)
+                self._emit_stage('embed', offset, len(chunks), f'sub-batch {batch_start // sub_batch_size + 1} done, {rate:.0f} chunks/sec')
+                logger.info('Embed sub-batch %d-%d complete (%d/%d, %.0f chunks/sec)', batch_start, batch_end, offset, len(chunks), rate)
+                self._emit_stats(stats)
+                if self._enforce_embed_speed_gate(stats, batch_count=batch_count, batch_elapsed=batch_elapsed, total_vectors=offset):
+                    break
+            return np.array(vectors_mmap[:offset], dtype=np.float16)
+        finally:
+            del vectors_mmap
+            try:
+                tmp_path.unlink(missing_ok=True)
+            except OSError:
+                pass
+
     def _flush_live_embed_batches(self, pending_chunks: list[dict], vector_batches: list[np.ndarray], stats: RunStats, *, force: bool=False) -> None:
         if not pending_chunks:
             return
```

TESTS:
- Run the large-batch embed path with `should_stop` returning True after the first sub-batch and assert the temporary `.dat` file is deleted.
- Run the large-batch embed path with an exception raised inside `embedder.embed_batch` and assert the temporary file is deleted.
- Run the small-batch path and assert behavior is unchanged (no temp file created).

RISKS:
- The extracted method is called only from the large-batch branch, so the small-batch path is untouched.
- `tempfile.NamedTemporaryFile(delete=False)` is safer than `mktemp` because it creates the file atomically; the `finally` block ensures cleanup even on early stop.
- If the process crashes after `tmp.close()` and before `tmp_path.unlink()`, the temp file may remain, which is acceptable for a crash scenario.

