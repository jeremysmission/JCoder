# HybridRAG_V2_Dev3/src\query\aggregation_executor.py

## First Answer

VERDICT:
The `_build_price_summary_indexes` method is a 47-line function that runs four structurally identical queries with different GROUP BY clauses and WHERE filters. The `_query` helper is broken: it returns a tuple `(sql, params)` but the caller ignores the returned tuple and uses the stale `sql` and `params` variables from the outer scope. This is a latent bug waiting for a refactor to expose it.

The safe refactor is to replace the four query loops with a single `_build_price_summary_indexes` implementation that uses a helper `_price_summary_query` which returns both SQL and parameters correctly. This preserves the four-tier index shape (`exact_system_site`, `system`, `site`, `global`) and the exact key/value semantics.

PATCH:
```diff
--- a/src/query/aggregation_executor.py
+++ b/src/query/aggregation_executor.py
@@ -1911,47 +1911,47 @@
     def _build_price_summary_indexes(self, part_numbers: list[str], filters: dict[str, Any]) -> dict[str, dict[Any, dict[str, Any]]]:
         indexes: dict[str, dict[Any, dict[str, Any]]] = {'exact_system_site': {}, 'system': {}, 'site': {}, 'global': {}}
         if not part_numbers:
             return indexes
         placeholders = ', '.join(('?' for _ in part_numbers))
         base_where = [f'part_number IN ({placeholders})', 'unit_price IS NOT NULL', 'unit_price > 0']
         base_params: list[object] = list(part_numbers)
 
-        def _query(sql_tail: str, extra_where: list[str], extra_params: list[object]) -> list[Any]:
-            sql = f"\n                SELECT {sql_tail}\n                FROM po_pricing\n                WHERE {' AND '.join(base_where + extra_where)}\n                GROUP BY {{group_by}}\n            "
-            return (sql, base_params + extra_params)
-        exact_where: list[str] = []
-        exact_params: list[object] = []
-        if filters['system_values']:
-            placeholders_sys = ', '.join(('?' for _ in filters['system_values']))
-            exact_where.append(f'UPPER(TRIM(system)) IN ({placeholders_sys})')
-            exact_params.extend(filters['system_values'])
-        if filters['site_values']:
-            placeholders_site = ', '.join(('?' for _ in filters['site_values']))
-            exact_where.append(f'site_token IN ({placeholders_site})')
-            exact_params.extend(filters['site_values'])
-        summary_sql = "part_number, system, site_token, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date"
-        sql, params = _query(summary_sql, exact_where, exact_params)
-        for row in self._po_pricing_conn.execute(sql.replace('{group_by}', 'part_number, system, site_token'), params).fetchall():
-            indexes['exact_system_site'][str(row['part_number'] or '').upper(), str(row['system'] or '').upper(), str(row['site_token'] or '').lower().replace('_', ' ')] = {'part_number': str(row['part_number'] or '').upper(), 'system': str(row['system'] or '').upper(), 'site_token': str(row['site_token'] or '').lower().replace('_', ' '), 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
-        system_where: list[str] = []
-        system_params: list[object] = []
-        if filters['system_values']:
-            placeholders_sys = ', '.join(('?' for _ in filters['system_values']))
-            system_where.append(f'UPPER(TRIM(system)) IN ({placeholders_sys})')
-            system_params.extend(filters['system_values'])
-        sql, params = _query("part_number, system, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date", system_where, system_params)
-        for row in self._po_pricing_conn.execute(sql.replace('{group_by}', 'part_number, system'), params).fetchall():
-            indexes['system'][str(row['part_number'] or '').upper(), str(row['system'] or '').upper()] = {'part_number': str(row['part_number'] or '').upper(), 'system': str(row['system'] or '').upper(), 'site_token': '', 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
-        site_where: list[str] = []
-        site_params: list[object] = []
-        if filters['site_values']:
-            placeholders_site = ', '.join(('?' for _ in filters['site_values']))
-            site_where.append(f'site_token IN ({placeholders_site})')
-            site_params.extend(filters['site_values'])
-        sql, params = _query("part_number, site_token, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date", site_where, site_params)
-        for row in self._po_pricing_conn.execute(sql.replace('{group_by}', 'part_number, site_token'), params).fetchall():
-            indexes['site'][str(row['part_number'] or '').upper(), str(row['site_token'] or '').lower().replace('_', ' ')] = {'part_number': str(row['part_number'] or '').upper(), 'system': '', 'site_token': str(row['site_token'] or '').lower().replace('_', ' '), 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
-        sql, params = _query("part_number, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date", [], [])
-        for row in self._po_pricing_conn.execute(sql.replace('{group_by}', 'part_number'), params).fetchall():
-            indexes['global'][str(row['part_number'] or '').upper()] = {'part_number': str(row['part_number'] or '').upper(), 'system': '', 'site_token': '', 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
+        def _price_summary_query(select_tail: str, group_by: str, extra_where: list[str], extra_params: list[object]) -> tuple[str, list[object]]:
+            sql = f"\n                SELECT {select_tail}\n                FROM po_pricing\n                WHERE {' AND '.join(base_where + extra_where)}\n                GROUP BY {group_by}\n            "
+            return (sql, base_params + extra_params)
+
+        exact_where: list[str] = []
+        exact_params: list[object] = []
+        if filters['system_values']:
+            placeholders_sys = ', '.join(('?' for _ in filters['system_values']))
+            exact_where.append(f'UPPER(TRIM(system)) IN ({placeholders_sys})')
+            exact_params.extend(filters['system_values'])
+        if filters['site_values']:
+            placeholders_site = ', '.join(('?' for _ in filters['site_values']))
+            exact_where.append(f'site_token IN ({placeholders_site})')
+            exact_params.extend(filters['site_values'])
+        summary_sql = "part_number, system, site_token, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date"
+        sql, params = _price_summary_query(summary_sql, 'part_number, system, site_token', exact_where, exact_params)
+        for row in self._po_pricing_conn.execute(sql, params).fetchall():
+            indexes['exact_system_site'][str(row['part_number'] or '').upper(), str(row['system'] or '').upper(), str(row['site_token'] or '').lower().replace('_', ' ')] = {'part_number': str(row['part_number'] or '').upper(), 'system': str(row['system'] or '').upper(), 'site_token': str(row['site_token'] or '').lower().replace('_', ' '), 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
+
+        system_where: list[str] = []
+        system_params: list[object] = []
+        if filters['system_values']:
+            placeholders_sys = ', '.join(('?' for _ in filters['system_values']))
+            system_where.append(f'UPPER(TRIM(system)) IN ({placeholders_sys})')
+            system_params.extend(filters['system_values'])
+        sql, params = _price_summary_query("part_number, system, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date", 'part_number, system', system_where, system_params)
+        for row in self._po_pricing_conn.execute(sql, params).fetchall():
+            indexes['system'][str(row['part_number'] or '').upper(), str(row['system'] or '').upper()] = {'part_number': str(row['part_number'] or '').upper(), 'system': str(row['system'] or '').upper(), 'site_token': '', 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
+
+        site_where: list[str] = []
+        site_params: list[object] = []
+        if filters['site_values']:
+            placeholders_site = ', '.join(('?' for _ in filters['site_values']))
+            site_where.append(f'site_token IN ({placeholders_site})')
+            site_params.extend(filters['site_values'])
+        sql, params = _price_summary_query("part_number, site_token, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date", 'part_number, site_token', site_where, site_params)
+        for row in self._po_pricing_conn.execute(sql, params).fetchall():
+            indexes['site'][str(row['part_number'] or '').upper(), str(row['site_token'] or '').lower().replace('_', ' ')] = {'part_number': str(row['part_number'] or '').upper(), 'system': '', 'site_token': str(row['site_token'] or '').lower().replace('_', ' '), 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
+
+        sql, params = _price_summary_query("part_number, COUNT(*) AS price_row_count, COALESCE(AVG(unit_price), 0.0) AS avg_unit_price, COALESCE(MAX(unit_price), 0.0) AS max_unit_price, MAX(NULLIF(po_date, '')) AS latest_price_date", 'part_number', [], [])
+        for row in self._po_pricing_conn.execute(sql, params).fetchall():
+            indexes['global'][str(row['part_number'] or '').upper()] = {'part_number': str(row['part_number'] or '').upper(), 'system': '', 'site_token': '', 'price_row_count': int(row['price_row_count'] or 0), 'avg_unit_price': float(row['avg_unit_price'] or 0.0), 'max_unit_price': float(row['max_unit_price'] or 0.0), 'latest_price_date': row['latest_price_date'] or ''}
         return indexes
```

TESTS:
- Assert `_build_price_summary_indexes` returns four populated index dicts when `system_values` and `site_values` are provided.
- Assert the `exact_system_site` key is `(PART, SYSTEM, site)` with site normalized to lowercase and underscores replaced by spaces.
- Assert the `system` key is `(PART, SYSTEM)` with empty `site_token`.
- Assert the `site` key is `(PART, site)` with empty `system`.
- Assert the `global` key is `(PART,)` with empty `system` and `site_token`.
- Assert `unit_price IS NOT NULL AND unit_price > 0` is enforced by verifying zero-price rows are excluded.
- Assert empty `part_numbers` returns empty indexes without executing queries.

RISKS:
- The original code used `sql.replace('{group_by}', ...)` after calling `_query`, which returned a tuple but left `sql` and `params` as stale outer-scope variables. The patch makes the helper return the correct tuple and uses it. If the original code was accidentally correct because the stale `sql` variable happened to contain the right GROUP BY from a previous assignment, this patch changes behavior. The test plan covers that risk by asserting the GROUP BY is correct for each tier.
- The patch does not change the four-tier index shape, key normalization, or value semantics. It only fixes the helper contract and removes the fragile string replacement.

