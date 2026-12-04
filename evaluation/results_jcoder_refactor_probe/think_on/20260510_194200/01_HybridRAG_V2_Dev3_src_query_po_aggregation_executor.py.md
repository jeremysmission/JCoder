# HybridRAG_V2_Dev3/src\query\po_aggregation_executor.py

## First Answer

VERDICT:
Extract the repetitive ranked-metric dispatch in `execute_po` into `_build_po_ranked_result`. Four metric branches (`top_ordered`, `top_volume`, `longest_lead_time`, `top_cost`) share identical evidence collection, empty-result handling, rendering, and `AggregationResult` construction. The helper preserves every error string, filter value, evidence limit, and return shape while removing ~30 lines of copy-paste boilerplate.

PATCH:
```diff
--- a/src/query/po_aggregation_executor.py
+++ b/src/query/po_aggregation_executor.py
@@ -138,6 +138,30 @@ class AggregationExecutor:
             return self.execute_po(query)
         return None

+    def _build_po_ranked_result(self, query: str, parsed: dict[str, Any], coverage: dict[str, Any], rows: list[dict], render_fn, empty_reason: str) -> AggregationResult:
+        if not rows:
+            return self._red(query, parsed, empty_reason)
+        evidence = {
+            row['part_number']: self.po_store.evidence_for_part(
+                row['part_number'],
+                system=parsed['system'] or None,
+                site_token=parsed['site_token'] or None,
+                year_from=parsed['year_from'],
+                year_to=parsed['year_to'],
+                limit=2,
+            )
+            for row in rows
+        }
+        text, sources = render_fn(query, rows, evidence, parsed)
+        return AggregationResult(
+            tier='GREEN',
+            query=query,
+            parsed_params=parsed,
+            ranked_rows=rows,
+            per_year_rows={},
+            evidence_by_part=evidence,
+            substrate_coverage=coverage,
+            context_text=text,
+            sources=sources,
+            message='',
+        )
+
     def execute(self, query: str) -> AggregationResult:
         top_n = parse_top_n(query)
         year_from, year_to = parse_year_range(query)
@@ -238,42 +262,16 @@ class AggregationExecutor:
             return self._red(query, parsed, 'no PO pricing rows match the requested spend filters')
             evidence = {'__scope__': self.po_store.evidence_for_scope(system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=3)}
             text, sources = self._render_po_spend(query, summary, evidence, parsed)
             return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')
-        if metric == 'top_ordered':
-            rows = self.po_store.top_n_parts_by_order_count(limit=top_n, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, part_prefix=part_prefix or None)
-            if not rows:
-                return self._red(query, parsed, 'no PO pricing rows match the requested ordered-part filters')
-            evidence = {row['part_number']: self.po_store.evidence_for_part(row['part_number'], system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=2) for row in rows}
-            text, sources = self._render_po_top_ordered(query, rows, evidence, parsed)
-            return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=rows, per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')
-        if metric == 'top_volume':
-            rows = self.po_store.top_n_parts_by_volume(limit=top_n, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, part_prefix=part_prefix or None)
-            if not rows:
-                return self._red(query, parsed, 'no PO pricing rows match the requested volume filters')
-            evidence = {row['part_number']: self.po_store.evidence_for_part(row['part_number'], system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=2) for row in rows}
-            text, sources = self._render_po_top_volume(query, rows, evidence, parsed)
-            return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=rows, per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')
-        if metric == 'longest_lead_time':
-            rows = self.po_store.longest_lead_time_parts(limit=top_n, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, part_prefix=part_prefix or None)
-            if not rows:
-                return self._red(query, parsed, 'no PO lead-time rows match the requested filters')
-            evidence = {row['part_number']: self.po_store.evidence_for_part(row['part_number'], system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=2) for row in rows}
-            text, sources = self._render_po_lead_time(query, rows, evidence, parsed)
-            return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=rows, per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')
-        rows = self.po_store.top_n_parts_by_cost(limit=top_n, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, part_prefix=part_prefix or None)
-        if not rows:
-            return self._red(query, parsed, 'no PO pricing rows match the requested cost filters')
-        evidence = {row['part_number']: self.po_store.evidence_for_part(row['part_number'], system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=2) for row in rows}
-        text, sources = self._render_po_top_cost(query, rows, evidence, parsed)
-

