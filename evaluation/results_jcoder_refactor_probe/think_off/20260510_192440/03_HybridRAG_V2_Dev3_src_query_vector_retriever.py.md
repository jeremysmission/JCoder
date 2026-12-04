# HybridRAG_V2_Dev3/src\query\vector_retriever.py

## First Answer

VERDICT:
The `_metadata_filter_groups` method is a 120-line combinatorial factory that mixes entity extraction, intent classification, group construction, and post-processing. It is the highest-value refactor because it is the most likely to regress during maintenance. The patch extracts the group construction into a focused `_build_metadata_filter_groups` helper and moves the post-processing (program expansion, deduplication) into the caller. This preserves the exact sequence of operations and the final output while making the method testable in isolation.

PATCH:
```diff
--- a/src/query/vector_retriever.py
+++ b/src/query/vector_retriever.py
@@ -137,10 +137,10 @@ class VectorRetriever:
         document_types = self._extract_document_types(lower)
         document_categories = self._extract_document_categories(lower)
         groups: list[dict[str, object]] = []
-        if self._looks_like_cap_query(lower):
-            cap_group: dict[str, object] = {'cdrl_code': 'A001', 'is_filed_deliverable': True}
-            if incident_id:
-                cap_group['incident_id'] = incident_id
-            if site:
-                cap_group['site_terms'] = [site]
-            if contract_number:
-                cap_group['contract_number'] = contract_number
-            if source_exts:
-                cap_group['source_exts'] = source_exts
-            groups.append(cap_group)
-            if incident_id:
-                incident_group = {'incident_id': incident_id, 'is_filed_deliverable': True}
-                if site:
-                    incident_group['site_terms'] = [site]
-                groups.append(incident_group)
-        if po_number:
-            po_group: dict[str, object] = {'po_number': po_number}
-            if site:
-                po_group['site_terms'] = [site]
-            if source_exts:
-                po_group['source_exts'] = source_exts
-            groups.append(po_group)
-            groups.append({'po_number': po_number})
-        for code in cdrl_codes:
-            base: dict[str, object] = {'cdrl_code': code}
-            if wants_reference_did:
-                base['is_reference_did'] = True
-            elif wants_filed:
-                base['is_filed_deliverable'] = True
-            if contract_number:
-                base['contract_number'] = contract_number
-            if site:
-                base['site_terms'] = [site]
-            if source_exts:
-                base['source_exts'] = source_exts
-            groups.append(base)
-            if wants_reference_did:
-                groups.append({'cdrl_code': code, 'is_reference_did': True})
-            if wants_filed:
-                groups.append({'cdrl_code': code, 'is_filed_deliverable': True})
-        if incident_id and (not self._looks_like_cap_query(lower)):
-            incident_group = {'incident_id': incident_id}
-            if wants_reference_did:
-                incident_group['is_reference_did'] = True
-            elif wants_filed or 'deliverable' in lower or 'submitted' in lower or ('filed' in lower):
-                incident_group['is_filed_deliverable'] = True
-            if site:
-                incident_group['site_terms'] = [site]
-            if contract_number:
-                incident_group['contract_number'] = contract_number
-            if source_exts:
-                incident_group['source_exts'] = source_exts
-            groups.append(incident_group)
-        if contract_number and (not cdrl_codes) and (not incident_id) and (not po_number):
-            contract_group: dict[str, object] = {'contract_number': contract_number}
-            if wants_filed:
-                contract_group['is_filed_deliverable'] = True
-            groups.append(contract_group)
-        if self._looks_like_shipment_query(lower) and site and (shipment_modes or source_exts):
-            shipment_group: dict[str, object] = {'site_terms': [site]}
-            if shipment_modes:
-                shipment_group['shipment_mode'] = shipment_modes[0]
-            if source_exts:
-                shipment_group['source_exts'] = source_exts
-            groups.append(shipment_group)
-        metadata_only_group: dict[str, object] = {}
-        if contract_periods:
-            metadata_only_group['contract_period'] = contract_periods[0]
-        if document_types:
-            metadata_only_group['document_type'] = document_types[0]
-        if document_categories:
-            metadata_only_group['document_category'] = document_categories[0]
-        if site and metadata_only_group:
-            metadata_only_group['site_terms'] = [site]
-        if source_exts and metadata_only_group:
-            metadata_only_group['source_exts'] = source_exts
-        if metadata_only_group:
-            if program_names:
-                for program_name in program_names:
-                    group = dict(metadata_only_group)
-                    group['program_name'] = program_name
-                    groups.append(group)
-            else:
-                groups.append(metadata_only_group)
-        for group in groups:
-            if contract_periods and 'contract_period' not in group:
-                group['contract_period'] = contract_periods[0]
-            if document_types and 'document_type' not in group:
-                group['document_type'] = document_types[0]
-            if document_categories and 'document_category' not in group:
-                group['document_category'] = document_categories[0]
-        groups = self._expand_program_name_variants(groups, program_names)
-        return self._dedupe_filter_groups(groups)
+        groups = self._build_metadata_filter_groups(
+            lower=lower,
+            cdrl_codes=cdrl_codes,
+            incident_id=incident_id,
+            contract_number=contract_number,
+            po_number=po_number,
+            site=site,
+            shipment_modes=shipment_modes,
+            wants_reference_did=wants_reference_did,
+            wants_filed=wants_filed,
+            source_exts=source_exts,
+            contract_periods=contract_periods,
+            program_names=program_names,
+            document_types=document_types,
+            document_categories=document_categories,
+        )
+        groups = self._expand_program_name_variants(groups, program_names)
+        return self._dedupe_filter_groups(groups)
+        # WHY: Translates ambiguous NL into precise store filter dictionaries. Without it, queries like "show me filed A001s for Okinawa" would rely entirely on vector similarity, missing exact metadata matches.
+        # ALGORITHM: 1. Normalize whitespace/case. 2. Extract entities via regex/heuristics. 3. Classify intent (CAP, shipment, procurement, reference DID).
+        # 4. Construct filter dictionaries based on intent combinations, adding fallback variants.
+        # 5. Expand program name variants via cross-product. 6. Dedupe identical filter sets.
+        # TRADEOFF: Hardcoded domain rules vs LLM parsing. Faster, cheaper, deterministic, but requires maintenance when business taxonomy changes.
+        # Clever: Generates multiple filter permutations to cover user phrasing variations without NLP overhead.

+    def _build_metadata_filter_groups(
+        self,
+        lower: str,
+        cdrl_codes: list[str],
+        incident_id: str | None,
+        contract_number: str | None,
+        po_number: str | None,
+        site: str | None,
+        shipment_modes: list[str],
+        wants_reference_did: bool,
+        wants_filed: bool,
+        source_exts: list[str],
+        contract_periods: list[str],
+        program_names: list[str],
+        document_types: list[str],
+        document_categories: list[str],
+    ) -> list[dict[str, object]]:
+        groups: list[dict[str, object]] = []
+        if self._looks_like_cap_query(lower):
+            cap_group: dict[str, object] = {'cdrl_code': 'A001', 'is_filed_deliverable': True}
+            if incident_id:
+                cap_group['incident_id'] = incident_id
+            if site:
+                cap_group['site_terms'] = [site]
+            if contract_number:
+                cap_group['contract_number'] = contract_number
+            if source_exts:
+                cap_group['source_exts'] = source_exts
+            groups.append(cap_group)
+            if incident_id:
+                incident_group = {'incident_id': incident_id, 'is_filed_deliverable': True}
+                if site:
+                    incident_group['site_terms'] = [site]
+                groups.append(incident_group)
+        if po_number:
+            po_group: dict[str, object] = {'po_number': po_number}
+            if site:
+                po_group['site_terms'] = [site]
+            if source_exts:
+                po_group['source_exts'] = source_exts
+            groups.append(po_group)
+            groups.append({'po_number': po_number})
+        for code in cdrl_codes:
+            base: dict[str, object] = {'cdrl_code': code}
+            if wants_reference_did:
+                base['is_reference_did'] = True
+            elif wants_filed:
+                base['is_filed_deliverable'] = True
+            if contract_number:
+                base['contract_number'] = contract_number
+            if site:
+                base['site_terms'] = [site]
+            if source_exts:
+                base['source_exts'] = source_exts
+            groups.append(base)
+            if wants_reference_did:
+                groups.append({'cdrl_code': code, 'is_reference_did': True})
+            if wants_filed:
+                groups.append({'cdrl_code': code, 'is_filed_deliverable': True})
+        if incident_id and (not self._looks_like_cap_query(lower)):
+            incident_group = {'incident_id': incident_id}
+            if wants_reference_did:
+                incident_group['is_reference_did'] = True
+            elif wants_filed or 'deliverable' in lower or 'submitted' in lower or ('filed' in lower):
+                incident_group['is_filed_deliverable'] = True
+            if site:
+                incident_group['site_terms'] = [site]
+            if contract_number:
+                incident_group['contract_number'] = contract_number
+            if source_exts:
+                incident_group['source_exts'] = source_exts
+            groups.append(incident_group)
+        if contract_number and (not cdrl_codes) and (not incident_id) and (not po_number):
+            contract_group: dict[str, object] = {'contract_number': contract_number}
+            if wants_filed:
+                contract_group['is_filed_deliverable'] = True
+            groups.append(contract_group)
+        if self._looks_like_shipment_query(lower) and site and (shipment_modes or source_exts):
+            shipment_group: dict[str, object] = {'site_terms': [site]}
+            if shipment_modes:
+                shipment_group['shipment_mode'] = shipment_modes[0]
+            if source_exts:
+                shipment_group['source_exts'] = source_exts
+            groups.append(shipment_group)
+        metadata_only_group: dict[str, object] = {}
+        if contract_periods:
+            metadata_only_group['contract_period'] = contract_periods[0]
+        if document_types:
+            metadata_only_group['document_type'] = document_types[0]
+        if document_categories:
+            metadata_only_group['document_category'] = document_categories[0]
+        if site and metadata_only_group:
+            metadata_only_group['site_terms'] = [site]
+        if source_exts and metadata_only_group:
+            metadata_only_group['source_exts'] = source_exts
+        if metadata_only_group:
+            if program_names:
+                for program_name in program_names:
+                    group = dict(metadata_only_group)
+                    group['program_name'] = program_name
+                    groups.append(group)
+            else:
+                groups.append(metadata_only_group)
+        for group in groups:
+            if contract_periods and 'contract_period' not in group:
+                group['contract_period'] = contract_periods[0]
+            if document_types and 'document_type' not in group:
+                group['document_type'] = document_types[0]
+            if document_categories and 'document_category' not in group:
+                group['document_category'] = document_categories[0]
+        return groups
+        # WHY: Constructs filter dictionaries from extracted entities and intent flags. Without it, the combinatorial logic would be buried in the parent method, making it impossible to test entity-to-filter mapping in isolation.
+        # ALGORITHM: 1. Build CAP groups if CAP intent detected. 2. Build PO groups if PO number present. 3. Build CDRL groups with reference/filed variants. 4. Build incident groups if not CAP. 5. Build contract-only group if no other entities. 6. Build shipment group if shipment intent. 7. Build metadata-only group with program name expansion. 8. Backfill contract_period/document_type/document_category into groups that lack them.
+        # TRADEOFF: Hardcoded domain rules vs LLM parsing. Faster, cheaper, deterministic, but requires maintenance when business taxonomy changes.

     def _dedupe_filter_groups(self, groups: list[dict[str, object]]) -> list[dict[str, object]]:
         deduped: list[dict[str, object]] = []
         seen: set[tuple[tuple[str, object], ...]] = set()
```

TESTS:
- Assert `_metadata_filter_groups` returns the same groups for a CAP query with incident ID, site, and contract number before and after the refactor.
- Assert PO-only queries produce both the site-augmented PO group and the bare PO group.
- Assert CDRL queries with `wants_reference_did=True` produce the reference DID variant group.
- Assert CDRL queries with `wants_filed=True` produce the filed deliverable variant group.
- Assert shipment queries with site and shipment modes produce the shipment group with `shipment_mode` set.
- Assert metadata-only queries with contract periods, document types, and document categories produce the correct backfilled groups.
- Assert program name expansion is applied after group construction by checking that groups without `program_name` are cloned for each program name.
- Assert deduplication removes identical filter dictionaries after expansion.

RISKS:
- The helper receives extracted entities by value, so mutation of the original query string cannot affect group construction. This is safe.
- The helper returns groups before program expansion and deduplication. The caller must apply those steps in the same order. The patch preserves that order.
- If a future change adds a new entity extraction that should influence group construction, the helper signature must be updated. This is a maintenance risk, not a behavior risk.

