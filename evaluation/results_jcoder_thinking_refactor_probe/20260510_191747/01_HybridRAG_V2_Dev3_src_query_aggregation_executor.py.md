# HybridRAG_V2_Dev3/src\query\aggregation_executor.py

## First Answer

VERDICT:
The `_exec_program_health_dashboard` function mixes alias resolution, portfolio row computation, health grading, and markdown rendering in one 87-line method. The alias resolution loop is O(systems × aliases) because it rebuilds the alias list on every iteration. Extracting the reverse-alias map and the health-grade policy into helpers preserves behavior while making the loop O(systems) and isolating grading policy for testing.

PATCH:
```diff
--- a/src/query/aggregation_executor.py
+++ b/src/query/aggregation_executor.py
@@ -2147,6 +2147,28 @@
         return AggregationResult(tier=tier, query=query, parsed_params={'intent': 'program_portfolio_rollup', 'year_from': year_from, 'year_to': year_to, 'systems': [r['system'] for r in portfolio_rows], 'system_count': system_count}, ranked_rows=[{k: v for k, v in r.items() if k not in {'coverage_gaps', 'tier'}} for r in portfolio_rows], per_year_rows={}, evidence_by_part={}, substrate_coverage={'systems_compared': system_count, 'has_coverage_gaps': any_gaps}, context_text='\n'.join(lines), sources=self._distinct_source_paths(self._failure_conn, "SELECT DISTINCT source_path FROM failure_events WHERE event_year >= ? AND event_year <= ? AND TRIM(COALESCE(source_path, '')) != '' ORDER BY source_path ASC LIMIT ?", [int(year_from), int(year_to)], limit=20), message=message)
 
+    def _resolve_system_canonical(self, discovered_systems: list[str], aliases: AliasTables) -> dict[str, str]:
+        reverse: dict[str, str] = {}
+        for canon_name, alias_list in aliases.system_to_aliases.items():
+            for alias in alias_list:
+                reverse[alias.upper()] = canon_name
+        return {sys_upper: reverse.get(sys_upper, '') for sys_upper in discovered_systems}
+
+    def _compute_health_grade(self, installed_qty: float, concerns: list[str]) -> str:
+        if installed_qty == 0:
+            return 'F'
+        if not concerns:
+            return 'A'
+        if len(concerns) == 1:
+            return 'B'
+        return 'C'
+
     def _exec_program_health_dashboard(self, query: str) -> AggregationResult | None:
         if not self._failure_conn:
             return self._substrate_missing('program_health_dashboard', 'failure_events')
@@ -2160,15 +2182,10 @@
             return self._red_result(query, 'program_health_dashboard', f'no systems found in failure_events for {year_from}-{year_to}')
         aliases = self._load_aliases()
+        system_canonical_map = self._resolve_system_canonical(discovered_systems, aliases)
         health_rows: list[dict[str, Any]] = []
         seen_labels: set[str] = set()
         for sys_upper in discovered_systems:
-            canon = ''
-            for canon_name, alias_list in aliases.system_to_aliases.items():
-                if sys_upper in [a.upper() for a in alias_list]:
-                    canon = canon_name
-                    break
+            canon = system_canonical_map.get(sys_upper, '')
             label = canon if canon else sys_upper.lower()
             if label in seen_labels:
                 continue
@@ -2199,14 +2216,7 @@
             concerns: list[str] = []
             if failure_rate > 0.3:
                 concerns.append(f'failure_rate={failure_rate:.2f}')
             if avg_lead_time is not None and avg_lead_time > 90:
                 concerns.append(f'avg_lead_time={avg_lead_time

