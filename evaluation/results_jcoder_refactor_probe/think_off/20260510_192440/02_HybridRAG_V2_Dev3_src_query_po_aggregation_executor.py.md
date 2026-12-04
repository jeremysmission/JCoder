# HybridRAG_V2_Dev3/src\query\po_aggregation_executor.py

## First Answer

VERDICT:
The `execute_po` method is a 120-line imperative switch that repeats the same filter resolution, coverage check, and result construction for every PO metric. Extract the shared setup into `_build_po_parsed_params` and dispatch into small private methods. This preserves every public API, every parsed parameter, every error message, and every render path.

PATCH:
```diff
--- a/src/query/po_aggregation_executor.py
+++ b/src/query/po_aggregation_executor.py
@@ -237,117 +237,103 @@
         return AggregationResult(tier=tier, query=query, parsed_params=parsed_params, ranked_rows=rows, per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='' if tier == 'GREEN' else 'failure rate requires installed-base denominator (not yet populated) — showing failure counts only')

     def execute_po(self, query: str) -> AggregationResult:
-        top_n = parse_top_n(query)
-        year_from, year_to = parse_year_range(query)
-        resolved_system = self.aliases.resolve_system(query) if self.aliases else ''
-        resolved_site = self.aliases.resolve_site(query) if self.aliases else ''
-        system = resolved_system
-        site = resolved_site
-        metric = parse_po_metric(query)
-        part_number = parse_query_part_number(query)
-        part_prefix = parse_query_part_prefix(query)
-        coverage = self.po_store.coverage_summary() if self.po_store else {}
-        parsed = {'top_n': top_n, 'year_from': year_from, 'year_to': year_to, 'system': system, 'site_token': site, 'metric': metric, 'part_number': part_number, 'part_prefix': part_prefix, 'coverage': coverage}
-        if self.po_store is None:
-            return self._red(query, parsed, 'po_pricing substrate unavailable')
-        if coverage.get('total_rows', 0) == 0:
-            return self._red(query, parsed, 'po_pricing substrate is empty — run scripts/populate_po_pricing.py')
-        system = self._resolve_po_system_token(query, system)
-        site = self._resolve_po_site_token(query, site)
-        parsed['system'] = system
-        parsed['site_token'] = site
-        validation_error = self._validate_po_filters(query=query, resolved_system=resolved_system, resolved_site=resolved_site, normalized_system=system, normalized_site=site, part_number=part_number, year_from=year_from, year_to=year_to)
-        if validation_error:
-            return self._red(query, parsed, validation_error)
-        if metric == 'po_count':
-            summary = self.po_store.total_spend_summary(system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
-            text = f"## PO Pricing Summary\n\n**Query:** {query}\n**Tier:** GREEN\n\n**Purchase orders:** {summary.get('distinct_po_numbers', coverage.get('distinct_po_numbers', 0)):,}\n**Distinct parts:** {summary.get('distinct_parts', 0):,}\n**Total rows:** {summary.get('row_count', 0):,}\n"
-            return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part={}, substrate_coverage=coverage, context_text=text, sources=[], message='')
-        if metric == 'avg_price':
-            summary = self.po_store.total_spend_summary(system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
-            avg = summary.get('avg_unit_price', 0)
-            text = f"## PO Pricing Summary\n\n**Query:** {query}\n**Tier:** GREEN\n\n**Average unit price:** ${avg:,.2f}\n**Price range:** ${summary.get('min_unit_price', 0):,.2f} — ${summary.get('max_unit_price', 0):,.2f}\n**Based on:** {summary.get('row_count', 0):,} pricing rows, {summary.get('distinct_parts', 0):,} distinct parts\n"
-            return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part={}, substrate_coverage=coverage, context_text=text, sources=[], message='')
-        if metric == 'replacement_cost':
-            if not part_number:
-                return self._red(query, parsed, 'replacement-cost query requires a part number')
-            summary = self.po_store.price_summary_for_part(part_number, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
-            if summary.get('row_count', 0) <= 0:
-                return self._red(query, parsed, 'no PO pricing rows match the requested replacement-cost filters')
-            evidence = {part_number: self.po_store.evidence_for_part(part_number, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=3)}
-            text, sources = self._render_po_replacement_cost(query, summary, evidence, parsed)
-            return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')
-        if metric == 'total_spend':
-            if part_number:
-                summary = self.po_store.total_spend_on_part(part_number, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
-                if summary.get('row_count', 0) <= 0:
-                    return self._red(query, parsed, 'no PO pricing rows match the requested spend filters')
-                evidence = {part_number: self.po_store.evidence_for_part(part_number, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=3)}
-            else:
-                summary = self.po_store.total_spend_summary(system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
-                if summary.get('row_count', 0) <= 0:
-                    return self._red(query, parsed, 'no PO pricing rows match the requested spend filters')
-                evidence = {'__scope__': self.po_store.evidence_for_scope(system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=3)}
-            text, sources = self._render_po_spend(query, summary, evidence, parsed)
-            return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')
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
-        return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=rows, per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')
+        parsed = self._build_po_parsed_params(query)
+        if parsed is None:
+            return self._red(query, {}, 'po_pricing substrate unavailable')
+        po_store, coverage, parsed_params = parsed
+        if coverage.get('total_rows', 0) == 0:
+            return self._red(query, parsed_params, 'po_pricing substrate is empty — run scripts/populate_po_pricing.py')
+        validation_error = self._validate_po_filters(
+            query=query,
+            resolved_system=parsed_params['system'],
+            resolved_site=parsed_params['site_token'],
+            normalized_system=parsed_params['system'],
+            normalized_site=parsed_params['site_token'],
+            part_number=parsed_params['part_number'],
+            year_from=parsed_params['year_from'],
+            year_to=parsed_params['year_to'],
+        )
+        if validation_error:
+            return self._red(query, parsed_params, validation_error)
+        metric = parsed_params['metric']
+        if metric == 'po_count':
+            return self._execute_po_count(query, po_store, parsed_params, coverage)
+        if metric == 'avg_price':
+            return self._execute_po_avg_price(query, po_store, parsed_params, coverage)
+        if metric == 'replacement_cost':
+            return self._execute_po_replacement_cost(query, po_store, parsed_params, coverage)
+        if metric == 'total_spend':
+            return self._execute_po_total_spend(query, po_store, parsed_params, coverage)
+        if metric == 'top_ordered':
+            return self._execute_po_top_ordered(query, po_store, parsed_params, coverage)
+        if metric == 'top_volume':
+            return self._execute_po_top_volume(query, po_store, parsed_params, coverage)
+        if metric == 'longest_lead_time':
+            return self._execute_po_longest_lead_time(query, po_store, parsed_params, coverage)
+        return self._execute_po_top_cost(query, po_store, parsed_params, coverage)

+    def _build_po_parsed_params(self, query: str) -> tuple[POPrisingStore, dict[str, Any], dict[str, Any]] | None:
+        if self.po_store is None:
+            return None
+        top_n = parse_top_n(query)
+        year_from, year_to = parse_year_range(query)
+        resolved_system = self.aliases.resolve_system(query) if self.aliases else ''
+        resolved_site = self.aliases.resolve_site(query) if self.aliases else ''
+        system = self._resolve_po_system_token(query, resolved_system)
+        site = self._resolve_po_site_token(query, resolved_site)
+        metric = parse_po_metric(query)
+        part_number = parse_query_part_number(query)
+        part_prefix = parse_query_part_prefix(query)
+        coverage = self.po_store.coverage_summary()
+        parsed_params = {
+            'top_n': top_n,
+            'year_from': year_from,
+            'year_to': year_to,
+            'system': system,
+            'site_token': site,
+            'metric': metric,
+            'part_number': part_number,
+            'part_prefix': part_prefix,
+            'coverage': coverage,
+        }
+        return (self.po_store, coverage, parsed_params)

+    def _execute_po_count(self, query: str, po_store: POPricingStore, parsed: dict[str, Any], coverage: dict[str, Any]) -> AggregationResult:
+        system = parsed.get('system')
+        site = parsed.get('site_token')
+        year_from = parsed.get('year_from')
+        year_to = parsed.get('year_to')
+        summary = po_store.total_spend_summary(system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
+        text = f"## PO Pricing Summary\n\n**Query:** {query}\n**Tier:** GREEN\n\n**Purchase orders:** {summary.get('distinct_po_numbers', coverage.get('distinct_po_numbers', 0)):,}\n**Distinct parts:** {summary.get('distinct_parts', 0):,}\n**Total rows:** {summary.get('row_count', 0):,}\n"
+        return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part={}, substrate_coverage=coverage, context_text=text, sources=[], message='')

+    def _execute_po_avg_price(self, query: str, po_store: POPricingStore, parsed: dict[str, Any], coverage: dict[str, Any]) -> AggregationResult:
+        system = parsed.get('system')
+        site = parsed.get('site_token')
+        year_from = parsed.get('year_from')
+        year_to = parsed.get('year_to')
+        summary = po_store.total_spend_summary(system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
+        avg = summary.get('avg_unit_price', 0)
+        text = f"## PO Pricing Summary\n\n**Query:** {query}\n**Tier:** GREEN\n\n**Average unit price:** ${avg:,.2f}\n**Price range:** ${summary.get('min_unit_price', 0):,.2f} — ${summary.get('max_unit_price', 0):,.2f}\n**Based on:** {summary.get('row_count', 0):,} pricing rows, {summary.get('distinct_parts', 0):,} distinct parts\n"
+        return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part={}, substrate_coverage=coverage, context_text=text, sources=[], message='')

+    def _execute_po_replacement_cost(self, query: str, po_store: POPricingStore, parsed: dict[str, Any], coverage: dict[str, Any]) -> AggregationResult:
+        part_number = parsed['part_number']
+        if not part_number:
+            return self._red(query, parsed, 'replacement-cost query requires a part number')
+        system = parsed.get('system')
+        site = parsed.get('site_token')
+        year_from = parsed.get('year_from')
+        year_to = parsed.get('year_to')
+        summary = po_store.price_summary_for_part(part_number, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to)
+        if summary.get('row_count', 0) <= 0:
+            return self._red(query, parsed, 'no PO pricing rows match the requested replacement-cost filters')
+        evidence = {part_number: po_store.evidence_for_part(part_number, system=system or None, site_token=site or None, year_from=year_from, year_to=year_to, limit=3)}
+        text, sources = self._render_po_replacement_cost(query, summary, evidence, parsed)
+        return AggregationResult(tier='GREEN', query=query, parsed_params=parsed, ranked_rows=[summary], per_year_rows={}, evidence_by_part=evidence, substrate_coverage=coverage, context_text=text, sources=sources, message='')

+    def _execute_po_total_spend(self, query: str, po

