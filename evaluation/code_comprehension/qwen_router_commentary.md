# Qwen3.6 Commentary on V2 Query Router
## Time: 222s

Based on the provided Python source code for `HybridRAG V2`, here is a thorough technical explanation of the module’s architecture, logic, and design intent.

### 1. What does this module do?

This module implements the **Query Routing and Classification Engine** for a Hybrid Retrieval-Augmented Generation (RAG) system. Its primary responsibility is to analyze an incoming user query and determine the optimal retrieval strategy.

It acts as a "traffic controller" that decides whether a query should be handled via:
*   **Semantic Search** (vector similarity).
*   **Entity/Keyword Search** (exact matching or structured filtering).
*   **Aggregation/Tabular Analysis** (SQL-like or structured data extraction).
*   **Complex Decomposition** (breaking a multi-part question into sub-queries).

It achieves this by combining **LLM-based intent classification** with **deterministic rule-based guards** to ensure reliability, especially when the LLM is unavailable or produces low-confidence outputs.

---

### 2. Key Classes and Their Responsibilities

#### `QueryClassification` (Dataclass)
*   **Responsibility:** The central data structure representing the result of the routing process.
*   **Key Fields:**
    *   `query_type`: The primary strategy (`SEMANTIC`, `ENTITY`, `AGGREGATE`, `TABULAR`, `COMPLEX`).
    *   `sub_queries`: A list of `SubQuery` objects if the original query was decomposed.
    *   `entity_filters`: Structured filters (`entity_type`, `text_pattern`, `site_filter`) extracted for precise retrieval.
    *   `expanded_query`: An LLM-enhanced version of the query for better semantic matching.
    *   `route_trace`: A list of dictionaries logging every decision step (LLM parse, guard overrides, etc.) for observability and debugging.

#### `SubQuery` (Dataclass)
*   **Responsibility:** Represents a decomposed part of a complex query.
*   **Key Fields:** `query_text` and `query_type`.

#### `QueryRouter` (Main Class)
*   **Responsibility:** Orchestrates the classification process.
*   **Key Methods:**
    *   `classify(query)`: The public entry point. It attempts LLM classification, falls back to rules if the LLM is down, and applies safety guards.
    *   `_llm_classify(query)`: Sends the query to the LLM with a strict JSON schema to get structured intent.
    *   `_fallback_classify(query)`: A deterministic, regex/heuristic-based classifier used when the LLM is unavailable or fails.
    *   `_apply_routing_guards(classification)`: A critical post-processing step that validates and potentially overrides the LLM’s decision based on deterministic signals.
    *   `compile_aggregation_plan(query)`: Delegates to an external planner for complex aggregation tasks.

---

### 3. What Routing Strategy Does It Implement?

The module implements a **Hybrid LLM + Deterministic Guard Routing Strategy**.

1.  **Primary Path (LLM-Driven):**
    *   The `QueryRouter` sends the query to an LLM (`self.llm.call`) with a strict JSON schema (`ROUTER_SCHEMA`).
    *   The LLM returns a structured object containing the `query_type`, `sub_queries`, `entity_filters`, and `expanded_query`.
    *   This allows for nuanced understanding of intent, such as recognizing that "Show me sales for Q1 in New York" is an `AGGREGATE` query requiring specific filters.

2.  **Fallback Path (Rule-Based):**
    *   If `self.llm.available` is `False` or an exception occurs, `_fallback_classify` is triggered.
    *   It uses `_deterministic_type` (likely regex or keyword matching) to guess the type.
    *   It extracts basic filters using `_extract_fallback_filters`.

3.  **Guardrails (Deterministic Overrides):**
    *   Regardless of the source (LLM or Fallback), the result passes through `_apply_routing_guards`.
    *   **Type Override:** If the deterministic signal strongly suggests a type (e.g., a SQL-like pattern), it overrides the LLM’s choice.
    *   **Entity Demotion:** If the LLM says `ENTITY` but no strong filters were parsed, it demotes the type to `SEMANTIC` to avoid failed exact matches.
    *   **Sub-query Validation:** Ensures that `COMPLEX` queries have valid sub-queries, or defaults to a single semantic sub-query if decomposition failed.

---

### 4. Key Design Decisions

1.  **Strict JSON Schema Enforcement:**
    *   The `ROUTER_SCHEMA` uses `strict: True` and `additionalProperties: False`. This forces the LLM to output only valid, predictable structures, reducing parsing errors.

2.  **Observability via `route_trace`:**
    *   Every significant decision (LLM parse, guard override, fallback) is logged into the `QueryClassification.route_trace` list. This is crucial for debugging why a query was routed a certain way in production.

3.  **Resilience via Fallbacks:**
    *   The system is designed to degrade gracefully. If the LLM is down, it doesn’t crash; it switches to a simpler, rule-based classifier.

4.  **Separation of Concerns:**
    *   Classification (`QueryRouter`) is separated from Aggregation Planning (`AggregationPlan`). The router decides *what* to do; the planner decides *how* to execute complex aggregations.

5.  **Configurable Bias:**
    *   The `router_opportunity_bias` parameter (default 5.0) suggests a tunable mechanism to influence routing decisions, possibly favoring certain types of queries under specific conditions.

6.  **Deterministic Guards as Safety Net:**
    *   The `_apply_routing_guards` method acts as a "sanity check." It prevents the LLM from making obviously wrong decisions (e.g., classifying a clear SQL query as `SEMANTIC`).

---

### 5. What Problem Was It Designed to Solve?

This module solves the **"One-Size-Fits-All" Retrieval Problem** in RAG systems.

*   **Problem:** Standard RAG systems use vector search for everything. This fails for:
    *   Exact entity matches (e.g., "Find user ID 12345").
    *   Aggregations (e.g., "What was the total revenue in 2023?").
    *   Complex multi-part questions.
*   **Solution:** By classifying queries upfront, the system can route them to specialized retrievers:
    *   `SEMANTIC` → Vector DB.
    *   `ENTITY` → Keyword/Exact Match Index.
    *   `AGGREGATE`/`TABULAR` → SQL Engine or Structured Data Store.
    *   `COMPLEX` → Decomposition into sub-queries.

It also solves the **LLM Reliability Problem** by adding deterministic guards and fallbacks, ensuring the system remains functional even if the LLM is slow, expensive, or unavailable.

---

### 6. How Would You Explain This to a New Developer?

"Think of this module as the **brain** of our RAG system. When a user asks a question, we don’t just throw it into a vector database. Instead, this `QueryRouter` figure out *what kind* of question it is.

1.  **It asks an LLM:** 'Is this a semantic question, a specific entity lookup, or a data aggregation request?' The LLM returns a structured answer.
2.  **It checks its work:** We have a set of 'guards' that verify the LLM’s answer. If the LLM says 'Semantic' but the query looks like a SQL statement, the guards will override it to 'Tabular'.
3.  **It has a backup plan:** If the LLM is down, it uses simple rules (regex/keywords) to guess the intent.
4.  **It keeps a diary:** Every decision is logged in `route_trace` so we can debug why a query was routed a certain way.

Your job is to ensure the LLM prompt (`ROUTER_SYSTEM_PROMPT`) and the JSON schema (`ROUTER_SCHEMA`) are accurate, and that the deterministic guards (`_apply_routing_guards`) correctly handle edge cases."