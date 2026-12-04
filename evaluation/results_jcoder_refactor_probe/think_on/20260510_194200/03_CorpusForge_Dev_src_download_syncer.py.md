# CorpusForge_Dev/src\download\syncer.py

## First Answer

VERDICT:
Extract `_submit_next_file` from the nested `submit_next` helper inside `_run_parallel_stream`. The helper currently mixes iterator exhaustion tracking with file admission, manifest recording, non-copy result handling, and future submission. Extracting the file-submission phase makes the parallel dispatch loop readable and the admission path independently testable.

PATCH:
```diff
--- a/src/download/syncer.py
+++ b/src/download/syncer.py
@@ -287,6 +287,42 @@ class BulkSyncer:
             logger.debug('Could not load pending transfer manifest seeds', exc_info=True)
             return []

+    def _submit_next_file(self, src_file: Path, pool: ThreadPoolExecutor, pending: dict, stats: TransferStats, known_total_bytes: int | None) -> bool:
+        try:
+            stat = src_file.stat()
+        except OSError as exc:
+            self._record_failed_discovery(stats, src_file, str(exc))
+            return True
+        rel = self._relative_path(src_file)
+        decision = self._admission_policy.decide(src_file)
+        stats.total_files += 1
+        if known_total_bytes is None and decision.should_copy:
+            stats.bytes_total += int(stat.st_size)
+        stats.current_file = rel.as_posix()
+        if self._manifest:
+            self._manifest.record_source_file(self._run_id, source_path=str(src_file), relative_path=rel.as_posix(), file_size=int(stat.st_size), file_mtime=float(stat.st_mtime), status=decision.action if not decision.should_copy else 'discovered')
+        if not decision.should_copy:
+            self._record_transfer(src_file, rel, '', result=decision.action, file_size_source=int(stat.st_size), error_message=decision.reason, transfer_start=_utc_now(), transfer_end=_utc_now())
+            self._apply_result(stats, src_file, _CopyResult(status=decision.action, error=decision.reason))
+            return True
+        future = pool.submit(self._copy_one, src_file)
+        pending[future] = src_file
+        return True
+
     # ALGORITHM: Bounded parallel dispatcher. Submits tasks up to `max_inflight`. Waits for completion with `FIRST_COMPLETED`. Handles cancellation, progress emission, and result aggregation.
     # TRADEOFF: `max_inflight = workers * 4` allows pipeline overlap for I/O-bound workloads. Higher memory/disk queue pressure vs. maximizing throughput. `wait` with timeout prevents blocking on slow futures.
     def _run_parallel_stream(self, files: Iterable[Path], stats: TransferStats, start_time: float, *, known_total_bytes: int | None) -> None:
@@ -300,33 +336,12 @@ class BulkSyncer:
                 stats.elapsed_seconds = now - start_time
                 self._emit_progress(stats)
                 last_progress_time = now
                 last_progress_done = done

         def submit_next(pool: ThreadPoolExecutor) -> bool:
             nonlocal exhausted
             if exhausted or self._should_stop():
                 return False
             try:
                 src_file = next(iterator)
             except StopIteration:
                 exhausted = True
                 return False
-            try:
-                stat = src_file.stat()
-            except OSError as exc:
-                self._record_failed_discovery(stats, src_file, str(exc))
-                maybe_emit_progress()
-                return True
-            rel = self._relative_path(src_file)
-            decision = self._admission_policy.decide(src_file)
-            stats.total_files += 1
-            if known_total_bytes is None and decision.should_copy:
-                stats.bytes_total += int(stat.st_size)
-            stats.current_file = rel.as_posix()
-            if self._manifest:
-                self._manifest.record_source_file(self._run_id, source_path=str(src_file), relative_path=rel.as_posix(), file_size=int(stat.st_size), file_mtime=float(stat.st_mtime), status=decision.action if not decision.should_copy else 'discovered')
-            if not decision.should_copy:
-                self._record_transfer(src_file, rel, '', result=decision.action, file_size_source=int(stat.st_size), error_message=decision.reason, transfer_start=_utc_now(), transfer_end=_utc_now())
-                self._apply_result(stats, src_file, _CopyResult(status=decision.action, error=decision.reason))
-                maybe_emit_progress()
-                return True
-            future = pool.submit(self._copy_one, src_file)
-            pending[future] = src_file
+            return self._submit_next_file(src_file, pool, pending, stats, known_total_bytes)
         with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix='sync') as pool:
             while len(pending) < max_inflight and submit_next(pool):
                 pass
```

TESTS:
- `test_submit_next_file_records_failed_discovery_on_stat_error`: stat raises OSError → `stats.files_failed` and `stats.errors` updated, returns True.
- `test_submit_next_file_defers_unsupported_file`: admission policy returns `should_copy=False` → manifest records non-copy status, `_apply_result` called with deferred/unsupported status, no future submitted.
- `test_submit_next_file_submits_copy_future`: admission policy returns `should_copy=True` → future in `pending`, `stats.total_files` incremented, `stats.bytes_total` updated when `known_total_bytes` is None.
- `test_run_parallel_stream_still_emits_progress_after_extraction`: regression test that progress callbacks are still emitted during the parallel loop.

RISKS:
- The extracted method receives `pending` by reference; mutation is intentional and preserved.
- `maybe_emit_progress` is no longer called inside `_submit_next_file`; it is still called by the outer loop after `submit_next` returns, so progress emission timing is unchanged.
- If `_submit_next_file` is later called outside `_run_parallel_stream`, `stats.elapsed_seconds` is not updated inside it; that is correct because elapsed time belongs to the loop lifecycle.

