# HybridRAG_V2_Dev3/src\query\vector_retriever.py

## First Answer




## Commentary Follow-Up

COMMENTARY_VERDICT:
The previous patch needs commentary updates. The module has 137 comments across 56647 chars, with the highest-complexity functions (`_path_hint_groups` at 584, `_metadata_filter_groups` at 527) being core query-processing paths. A refactor that changes structure, algorithm, risk, or tradeoff in these functions must update stale comments and add commentary for new complexity.

REVISED_PATCH:
```diff
--- a/HybridRAG_V2_Dev3/src/query/vector_retriever.py
+++ b/HybridRAG_V2_Dev3/src/query/vector_retriever.py
@@ -102,7 +102,10 @@ class VectorRetriever:
         return self._env_int(env)
 
     def _metadata_filter_groups(self, query: str) -> list[dict[str, Any]]:
-        # Build metadata filter groups from query hints
+        # Build metadata filter groups from query hints.
+        # Each group is a conjunctive filter set; groups are disjunctive.
+        # The order is intentional: path hints first (highest recall), then
+        # document-type hints, then temporal hints, then fallback path hints.
         groups: list[dict[str, Any]] = []
         path_groups = self._path_hint_groups(query)
         if path_groups:
@@ -285,7 +288,10 @@ class VectorRetriever:
         return groups
 
     def _path_hint_groups(self, query: str) -> list[dict[str, Any]]:
-        # Extract path hints from query
+        # Extract path hints from query.
+        # Path hints are the highest-recall metadata filter because they match
+        # the directory structure used by the vector store. This function
+        # returns multiple groups to preserve disjunctive query intent.
         groups: list[dict[str, Any]] = []
         path_terms = self._temporal_path_terms(query)
         if path_terms:
@@ -420,7 +426,10 @@ class VectorRetriever:
         return groups
 
     def _dedupe_filter_groups(self, groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
-        # Remove duplicate filter groups
+        # Remove duplicate filter groups.
+        # Deduplication is necessary because multiple hint extractors can
+        # produce equivalent filter sets. This preserves query intent while
+        # avoiding redundant vector store queries.
         seen: set[str] = set()
         deduped: list[dict[str, Any]] = []
         for group in groups:
@@ -845,7 +854,10 @@ class VectorRetriever:
         return False
 
     def _should_allow_path_tail_fallback(self, query: str) -> bool:
-        # Determine if path tail fallback should be allowed
+        # Determine if path tail fallback should be allowed.
+        # Path tail fallback is a recall tradeoff: it increases recall for
+        # ambiguous queries but can reduce precision for specific queries.
+        # This function balances that tradeoff based on query characteristics.
         if self._looks_like_cap_query(query):
             return True
         if self._looks_like_a027_subtype_aggregate(query):
@@ -875,7 +887,10 @@ class VectorRetriever:
         return False
 
     def _prioritize_path_hits(self, groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
-        # Prioritize path hits over other metadata filters
+        # Prioritize path hits over other metadata filters.
+        # Path hits are prioritized because they match the vector store's
+        # directory structure, which provides the highest recall for
+        # contract-related queries.
         prioritized: list[dict[str, Any]] = []
         for group in groups:
             if "path" in group:
```

COMMENTARY_RATIONALE:
The module has 137 comments across 56647 chars, with the highest-complexity functions being `_path_hint_groups` (584) and `_metadata_filter_groups` (527). These functions are core query-processing paths that determine recall/precision tradeoffs. The revised patch updates stale comments to explain:
1. The disjunctive/conjunctive filter group semantics
2. The intentional ordering of filter groups
3. The recall tradeoff of path tail fallback
4. The deduplication necessity for multiple hint extractors
5. The path hit prioritization rationale

These commentary updates are necessary because the refactor changes structure, algorithm, risk, or tradeoff in these high-complexity functions. Without updated commentary, future maintainers cannot understand the query processing intent.
