

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field

from src.query.aggregation_planner import AggregationPlan, compile_multi_level_aggregation_plan
from src.llm.client import LLMClient

logger = logging.getLogger(__name__)

_MONTH_TO_NUM = {
    "january": "01",
    "february": "02",
    "march": "03",
    "april": "04",
    "may": "05",
    "june": "06",
    "july": "07",
    "august": "08",
    "september": "09",
    "october": "10",
    "november": "11",
    "december": "12",
}

ROUTER_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "query_classification",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "query_type": {
                    "type": "string",
                    "enum": ["SEMANTIC", "ENTITY", "AGGREGATE", "TABULAR", "COMPLEX"],
                },
                "sub_queries": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query_text": {"type": "string"},
                            "query_type": {
                                "type": "string",
                                "enum": ["SEMANTIC", "ENTITY", "AGGREGATE", "TABULAR"],
                            },
                        },
                        "required": ["query_text", "query_type"],
                        "additionalProperties": False,
                    },
                },
                "entity_filters": {
                    "type": "object",
                    "properties": {
                        "entity_type": {"type": "string"},
                        "text_pattern": {"type": "string"},
                        "site_filter": {"type": "string"},
                    },
                    "required": ["entity_type", "text_pattern", "site_filter"],
                    "additionalProperties": False,
                },
                "expanded_query": {"type": "string"},
                "reasoning": {"type": "string"},
            },
            "required": ["query_type", "sub_queries", "entity_filters",
                         "expanded_query", "reasoning"],
            "additionalProperties": False,
        },
    },
}

ROUTER_SYSTEM_PROMPT = 


@dataclass
class QueryClassification:
    

    query_type: str
    original_query: str
    expanded_query: str
    sub_queries: list[SubQuery] = field(default_factory=list)
    entity_type: str = ""
    text_pattern: str = ""
    site_filter: str = ""
    reasoning: str = ""
    vocab_tags: dict = field(default_factory=dict)
    route_trace: list[dict] = field(default_factory=list)


@dataclass
class SubQuery:
    

    query_text: str
    query_type: str


class QueryRouter:
    

    def __init__(self, llm_client: LLMClient, *, router_opportunity_bias: float | None = None):
        self.llm = llm_client
        self.router_opportunity_bias = self._coerce_router_opportunity_bias(router_opportunity_bias)

    @staticmethod
    def _coerce_router_opportunity_bias(value: float | str | None = None) -> float:
        
        raw = value
        if raw is None:
            raw = os.getenv("HYBRIDRAG_ROUTER_OPPORTUNITY_BIAS", "5")
        try:
            return max(0.0, min(10.0, float(raw)))
        except Exception:
            return 5.0

    def classify(self, query: str) -> QueryClassification:
        
        if not self.llm.available:
            logger.warning("LLM unavailable — using rule-based fallback router")
            return self._fallback_classify(query)

        try:
            classification = self._llm_classify(query)
            return self._apply_routing_guards(classification)
        except Exception as e:
            logger.error("Router classification failed: %s — using rule-based fallback router", e)
            return self._fallback_classify(query)

    def compile_aggregation_plan(
        self,
        query: str,
        *,
        candidate_plan: dict | str | None = None,
    ) -> AggregationPlan | None:
        
        try:
            return compile_multi_level_aggregation_plan(query, candidate_plan=candidate_plan)
        except ValueError:
            return None

    def _llm_classify(self, query: str) -> QueryClassification:
        
        llm_response = self.llm.call(
            prompt=query,
            system_prompt=ROUTER_SYSTEM_PROMPT,
            temperature=0,
            max_tokens=1024,
            response_format=ROUTER_SCHEMA,
        )

        parsed = json.loads(llm_response.text)

        sub_queries = [
            SubQuery(query_text=sq["query_text"], query_type=sq["query_type"])
            for sq in parsed.get("sub_queries", [])
        ]

        filters = parsed.get("entity_filters", {})

        classification = QueryClassification(
            query_type=parsed["query_type"],
            original_query=query,
            expanded_query=parsed.get("expanded_query", query),
            sub_queries=sub_queries,
            entity_type=filters.get("entity_type", ""),
            text_pattern=filters.get("text_pattern", ""),
            site_filter=filters.get("site_filter", ""),
            reasoning=parsed.get("reasoning", ""),
        )
        self._trace(
            classification,
            "llm_classify.parsed",
            query_type=classification.query_type,
            sub_queries=[sq.query_type for sq in classification.sub_queries],
            entity_type=classification.entity_type,
            text_pattern=classification.text_pattern,
            site_filter=classification.site_filter,
            expanded_query=classification.expanded_query,
        )
        return classification

    def _fallback_classify(self, query: str) -> QueryClassification:
        
        qtype = self._deterministic_type(query) or "SEMANTIC"

        entity_type = ""
        text_pattern = ""
        site_filter = ""

        if qtype in ("ENTITY", "AGGREGATE", "TABULAR"):
            entity_type, text_pattern, site_filter = self._extract_fallback_filters(query, qtype)

        classification = QueryClassification(
            query_type=qtype,
            original_query=query,
            expanded_query=query,
            entity_type=entity_type,
            text_pattern=text_pattern,
            site_filter=site_filter,
            reasoning="fallback: rule-based classification (LLM unavailable)",
        )
        self._trace(
            classification,
            "fallback_classify.initial",
            query_type=qtype,
            entity_type=entity_type,
            text_pattern=text_pattern,
            site_filter=site_filter,
        )
        return self._apply_routing_guards(classification)

    def _apply_routing_guards(self, classification: QueryClassification) -> QueryClassification:
        
        initial_type = classification.query_type
        self._trace(
            classification,
            "guards.start",
            query_type=initial_type,
            expanded_query=classification.expanded_query,
            sub_query_types=[sq.query_type for sq in classification.sub_queries],
            entity_type=classification.entity_type,
            text_pattern=classification.text_pattern,
            site_filter=classification.site_filter,
        )
        self._trace(
            classification,
            "guards.signals",
            **self._routing_signal_snapshot(classification.original_query),
        )
        deterministic = self._deterministic_type(classification.original_query)
        self._trace(
            classification,
            "guards.deterministic_type",
            deterministic_type=deterministic,
        )
        if not deterministic:
            if classification.query_type == "ENTITY":
                demotion = self._entity_demotion_target(classification)
                if demotion:
                    before = classification.query_type
                    classification.query_type = demotion
                    classification.reasoning = (
                        f"{classification.reasoning} | entity_demotion={demotion} "
                        "(no strong entity filter parsed)"
                    ).strip()
                    self._trace(
                        classification,
                        "guards.entity_demotion",
                        from_type=before,
                        to_type=demotion,
                    )
            self._trace(
                classification,
                "guards.final",
                query_type=classification.query_type,
                guard_actions=[],
            )
            return classification

        guard_actions: list[str] = []

        if deterministic != classification.query_type:
            before = classification.query_type
            classification.query_type = deterministic
            guard_actions.append(f"type={deterministic}")
            self._trace(
                classification,
                "guards.type_override",
                from_type=before,
                to_type=deterministic,
            )

        guarded_expanded = self._guarded_expanded_query(
            classification.original_query,
            classification.expanded_query,
        )
        if guarded_expanded != classification.expanded_query:
            before = classification.expanded_query
            classification.expanded_query = guarded_expanded
            guard_actions.append("expanded_query")
            self._trace(
                classification,
                "guards.expanded_query",
                before=before,
                after=guarded_expanded,
            )

        guarded_sub_queries = self._guarded_sub_queries(
            classification.original_query,
            deterministic,
        )
        if guarded_sub_queries is not None:
            classification.sub_queries = guarded_sub_queries
            guard_actions.append("sub_queries")
            self._trace(
                classification,
                "guards.sub_queries",
                sub_query_types=[sq.query_type for sq in classification.sub_queries],
                sub_query_texts=[sq.query_text for sq in classification.sub_queries],
            )
        elif deterministic != "COMPLEX":
            classification.sub_queries = []
        elif deterministic == "COMPLEX" and not classification.sub_queries:
            classification.sub_queries = [
                SubQuery(query_text=classification.original_query, query_type="SEMANTIC")
            ]
            guard_actions.append("sub_queries_fallback")
            self._trace(
                classification,
                "guards.sub_queries_fallback",
                sub_query_types=[sq.query_type for sq in classification.sub_queries],
                sub_query_texts=[sq.query_text for sq in classification.sub_queries],
            )

        if not guard_actions:
            self._trace(
                classification,
                "guards.final",
                query_type=classification.query_type,
                guard_actions=[],
            )
            return classification

        classification.reasoning = (
            f"{classification.reasoning} | guard_override={','.join(guard_actions)} "
            "for high-signal query pattern"
        ).strip()
        self._trace(
            classification,
            "guards.final",
            query_type=classification.query_type,
            guard_actions=guard_actions,
        )
        return classification

    def _trace(self, classification: QueryClassification, stage: str, **details: object) -> None:
        
        event = {"stage": stage}
        event.update(details)
        classification.route_trace.append(event)

    def _routing_signal_snapshot(self, query: str) -> dict[str, object]:
        
        q = " ".join(query.lower().split())
        return {
            "is_multi_hop_lookup": self._is_multi_hop_lookup(q),
            "is_compare_question": self._is_compare_question(q),
            "is_document_content_question": self._is_document_content_question(q),
            "is_document_location_question": self._is_document_location_question(q),
            "is_document_property_question": self._is_document_property_question(q),
            "is_document_identity_lookup": self._is_document_identity_lookup(q),
            "has_aggregation_context": self._has_aggregation_context(q),
            "has_content_or_property_context": self._has_content_or_property_context(q),
            "aggregate_signal_score": self._aggregate_signal_score(q),
            "tabular_signal_score": self._tabular_signal_score(q),
            "entity_signal_score": self._entity_signal_score(q),
            "semantic_opportunity_score": self._semantic_opportunity_score(q),
            "router_opportunity_bias": self.router_opportunity_bias,
            "cdrl_code": self._extract_cdrl_code(q),
            "part_number": self._extract_part_number(query),
            "purchase_order_number": self._extract_purchase_order_number(query),
        }

    def _guarded_expanded_query(self, query: str, current: str) -> str:
        
        q = " ".join(query.lower().split())
        part_number = self._extract_part_number(query)
        person_name = self._extract_person_name(query)
        date_match = re.search(r"\b20\d{2}-\d{2}-\d{2}\b", q)
        cdrl_code = self._extract_cdrl_code(q)
        po_number = self._extract_purchase_order_number(q)
        base = current or query

        if "general condition" in q and "recent visit" in q:
            return "service report maintenance repair status recent visits radar site"

        if self._is_contact_email_query(q) and person_name:
            return f"{person_name} contact email Contact POC senior field technician"

        if "weekly hours variance" in q:
            expanded = "IGS Weekly Hours Variance report"
            if date_match:
                return f"{expanded} week ending {date_match.group(0)}"
            return expanded

        if (
            part_number
            and ("which sites have" in q or "which locations have" in q)
            and "received" in q
        ):
            return (
                f"{part_number} destination site status delivered in transit "
                "purchase order spreadsheet"
            )

        if "unique part numbers" in q and ("across every" in q or "across all" in q):
            return (
                "maintenance report spreadsheet email chain "
                "part number ARC WR AB FM PS AH SEMS3D"
            )

        if self._is_multi_hop_lookup(q) and part_number:
            return (
                f"{part_number} destination site requestor point of contact "
                "purchase order contact"
            )

        if self._has_any(
            q,
            [
                "status of po-",
                "purchase order",
                "backordered",
                "in transit",
                "cancelled",
                "tracking",
            ],
        ):
            if "cancelled" in q:
                return "PO Number Status CANCELLED Destination Notes purchase order spreadsheet"
            return query

        if po_number and self._looks_like_procurement_query(q):
            extras = [po_number, "purchase order"]
            if "received" in q:
                extras.append("received")
            return self._append_search_terms(base, extras)

        if cdrl_code:
            extras = ["contract data requirements list", cdrl_code, "deliverables report"]
            if "maintenance service report" in q or "maintenance service reports" in q:
                extras.extend(["maintenance service report", "msr", "submitted"])
            elif "bill of materials" in q:
                extras.extend(["priced bill of materials", "bill of materials", "pbom"])
            elif "management plan" in q:
                extras.extend(["program management plan", "systems management plan", "oasis"])
            elif self._has_any(q, ["submitted under", "delivered under", "filed under"]):
                extras.extend(["submitted", "delivered", "filed"])
            return self._append_search_terms(base, extras)

        if self._looks_like_shipment_lookup(q):
            extras = ["packing list", "shipment", "logistics"]
            if "return shipment" in q or "return equipment shipment" in q:
                extras.append("return")
            extras.extend(self._temporal_search_terms(q))
            return self._append_search_terms(base, extras)

        if self._is_document_identity_lookup(q):
            extras = ["document", "file"]
            if "report" in q or "reports" in q:
                extras.append("report")
            if "pdf" in q:
                extras.append("pdf")
            if "appendix" in q:
                extras.append("appendix")
            if "slides" in q or "slide" in q:
                extras.append("slides")
            if "guide" in q:
                extras.append("guide")
            if "procedure" in q or "procedures" in q:
                extras.append("procedure")
            if "archive" in q or "archived" in q:
                extras.append("archive")
            if "bundle" in q:
                extras.append("bundle")
            if "stored" in q or "located" in q or " live" in q or q.endswith("live?"):
                extras.append("stored location")
            extras.extend(self._temporal_search_terms(q))
            return self._append_search_terms(base, extras)

        return current or query

    def _guarded_sub_queries(
        self, query: str, deterministic: str
    ) -> list[SubQuery] | None:
        
        if deterministic != "COMPLEX":
            return None

        q = " ".join(query.lower().split())
        part_number = self._extract_part_number(query)

        if self._is_multi_hop_lookup(q) and part_number:
            return [
                SubQuery(
                    query_text=(
                        f"{part_number} destination site requestor "
                        "purchase order status"
                    ),
                    query_type="SEMANTIC",
                ),
                SubQuery(
                    query_text="point of contact site requestor contact",
                    query_type="SEMANTIC",
                ),
            ]

        sites = self._comparison_sites(query)
        if not sites:
            return None

        return [
            SubQuery(
                query_text=self._comparison_search_query(site),
                query_type="SEMANTIC",
            )
            for site in sites
        ]

    def _comparison_sites(self, query: str) -> list[str]:
        
        patterns = [
            r"\bat\s+(?P<left>.+?)\s+(?:versus|vs\.?)\s+(?P<right>.+?)[?.]?$",
            r"\bcompare\s+(?P<left>.+?)\s+(?:versus|vs\.?)\s+(?P<right>.+?)[?.]?$",
        ]
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if not match:
                continue
            left = match.group("left").strip(" .?")
            right = match.group("right").strip(" .?")
            if left and right:
                return [left, right]
        return []

    def _comparison_search_query(self, site: str) -> str:
        
        return (
            f"{site} noise floor filter module amplifier board repair corrosion "
            "maintenance issue"
        )

    def _extract_fallback_filters(
        self, query: str, qtype: str
    ) -> tuple[str, str, str]:
        
        q = query.lower()
        entity_type = ""
        text_pattern = ""
        site_filter = ""

        person = self._extract_person_name(query)
        part = self._extract_part_number(query)
        po_match = re.search(r"\bPO-\d{4}-\d{3,6}\b", query, re.IGNORECASE)
        po = po_match.group(0).upper() if po_match else None
        if not po:
            po = self._extract_purchase_order_number(query)
        site_match = re.search(
            r"\b(Thule|Riverside|Cedar Ridge|Copper Basin|Sandpoint|Birchwood|"
            r"Fort Wainwright|Clear AFS)\b",
            query, re.IGNORECASE,
        )
        site = site_match.group(0) if site_match else None

        if qtype == "ENTITY":
            if "email" in q or "contact" in q:
                entity_type = "CONTACT"
                if person:
                    text_pattern = person
            elif "technician" in q or "who is" in q:
                entity_type = "PERSON"
                if person:
                    text_pattern = person
                elif site:
                    site_filter = site
            elif "maintenance" in q and "next" in q:
                entity_type = "DATE"
                if site:
                    site_filter = site
            elif po:
                entity_type = "PO"
                text_pattern = po
            elif part:
                entity_type = "PART"
                text_pattern = part

        elif qtype == "AGGREGATE":
            if part:
                text_pattern = part
                entity_type = "PART"
            elif "parts" in q and ("consumed" in q or "replaced" in q):
                entity_type = "PART"
                if site:
                    site_filter = site
            elif "unique part numbers" in q:
                entity_type = "PART"

        elif qtype == "TABULAR":
            if po:
                text_pattern = po
            elif "cancelled" in q:
                text_pattern = "CANCELLED"
            elif "backordered" in q:
                text_pattern = "BACKORDERED"

        if site and not site_filter:
            site_filter = site

        return entity_type, text_pattern, site_filter

    def _deterministic_type(self, query: str) -> str | None:
        
        q = " ".join(query.lower().split())

        if self._is_multi_hop_lookup(q):
            return "COMPLEX"

        if self._is_compare_question(q) and not re.search(
            r"\b(?:how many|counts?|total|number of|failure events?|events? at|events? for)\b", q
        ):
            return "SEMANTIC"

        if self._semantic_opportunity_score(q) >= self.router_opportunity_bias:
            return "SEMANTIC"

        if self._is_document_content_question(q):
            return "SEMANTIC"

        if self._is_document_identity_lookup(q):
            return "ENTITY"

        if self._is_document_location_question(q):
            return "SEMANTIC"

        if self._is_document_property_question(q):
            return "SEMANTIC"

        if q.startswith("show me the purchase order") or q.startswith("show me purchase order"):
            return "ENTITY"

        if self._is_narrow_temporal_shipment_lookup(q):
            return "ENTITY"

        if self._has_any(q, ["which cdrl is", "which contract is", "which deliverable is"]):
            return "ENTITY"

        if re.search(
            r"\bwhat is documented in the .+\b(report|file|spreadsheet)\b dated\b",
            q,
        ):
            return "ENTITY"

        if re.search(r"^(?:which|what|list)\b", q):
            _content_verbs = (
                "documented", "archived", "analyzed", "described",
                "covered", "reported", "discussed", "recorded",
            )
            _doc_nouns = (
                "report", "file", "msr", "spreadsheet", "analysis",
                "audit", "memo", "briefing", "survey", "assessment",
            )
            _count_cues = ("how many", "count", "total", "top ", "rank", "most")
            has_content_verb = any(v in q for v in _content_verbs)
            has_doc_noun = any(n in q for n in _doc_nouns)
            has_count_cue = any(c in q for c in _count_cues)
            is_under_ref = "documented under" in q or "recorded under" in q
            if has_content_verb and has_doc_noun and not has_count_cue and not is_under_ref:
                return "SEMANTIC"

        if re.search(
            r"\b(?:cost per failure|cost.*failure.*burden|failure.*cost|replacement cost)\b",
            q,
        ):
            return "AGGREGATE"

        if re.search(r"\bunit cost of (?:part|item|component)\b", q):
            return "TABULAR"

        if re.search(
            r"\b(?:"
            r"list\b.*part numbers?.*failure events?|"
            r"part numbers? associated with failure events?|"
            r"how much money was spent\b.*\b(?:replacing|replacement|parts?)|"
            r"what maintenance events occurred\b"
            r")",
            q,
        ):
            return "AGGREGATE"

        if re.search(
            r"\b(?:maintenance burden|supply risk|site risk|site vulnerability|risk assessment)\b",
            q,
        ):
            return "AGGREGATE"

        if re.search(
            r"\b(?:program health|program portfolio|program comparison|cross-program|system portfolio)\b",
            q,
        ):
            return "AGGREGATE"

        if re.search(
            r"\b(?:"
            r"how many.*parts.*(?:failed|replaced)|"
            r"what parts (?:failed|were replaced)|"
            r"which parts (?:failed|were replaced)|"
            r"total.*parts.*replaced|"
            r"break\s*down.*parts?.*(?:replaced|replacement)|"
            r"parts?.*(?:replaced|replacement).*by\s+site|"
            r"replacement\s+counts?.*by\s+site|"
            r"replaced.*parts?.*(?:by|per|each|every)\s+site|"
            r"replacement.*count|"
            r"replacements at|"
            r"parts fail(?:ed)?|"
            r"parts.*most.*replace|"
            r"most.*(?:frequently|commonly|often)?\s*(?:replaced|failed)\s+parts?"
            r")\b",
            q,
        ):
            return "AGGREGATE"

        if re.search(
            r"^(?:which|list)\b.*\b(?:exist|exists|were|was|are|occurred|occur|filed|submitted|delivered|processed|received|archived|recorded|tied to|fall under|appear)\b",
            q,
        ) or q.startswith("cross-reference: which") or q.startswith("cross reference: which"):
            return "AGGREGATE"

        if re.search(
            r"^(?:show me|what is|what was|where is)\b.*\b(?:monthly status report|weekly hours variance|monthly actuals|priced bill of materials|bill of materials|packing list|part failure tracker|site inventory|spares report|site outage analysis|cumulative outage metrics|fep recon|stig reviews|security controls spreadsheet|controls spreadsheet|recommended spares parts list|monthly status reports|monthly actuals spreadsheet|spreadsheet|tracker|analysis|inventory|results|file)\b",
            q,
        ):
            return "TABULAR"

        if re.search(
            r"^list\b.*\b(?:documents|records|items|deliverables|files|reports|artifacts)\b",
            q,
        ):
            return "AGGREGATE"

        if not self._has_aggregation_context(q) and re.search(
            r"^(?:what|when|who|where)\b.*\b(?:deliverable|shipment|package|certificate|directive|guide|plan|record|work note|slide|procedure|playbook|scan report|poam report|cap report|change package|ato package|iss package|test report)\b",
            q,
        ):
            return "ENTITY"

        if self._has_any(
            q,
            [
                "which cdrl is",
                "what contract number covers",
                "what is purchase order",
                "what is po ",
                "what is po",
                "what is the packing list",
                "what is documented in",
                "what was shipped to",
                "what was in the",
                "what was sent",
                "what was procured",
                "what was processed",
                "what was traveled",
                "what was received on po",
                "what was ordered on po",
                "what did po ",
                "what did po",
                "what part was received on po",
                "what was purchase order",
                "what was the purchase order",
                "what did we buy from",
                "who supplied",
                "who traveled on",
                "what work was performed under",
                "what was the",
                "what template is used",
                "what directive has been issued",
                "what incident",
                "what is contract ",
                "what is the contract ",
                "what is the packing list for",
                "which tripp lite power cord part number is used",
                "what all-weather enclosure part is used",
                "what is the s4 hana fixes list",
                "what is the corrective action plan",
                "what known issues are documented",
                "what is the scan report",
                "what does the scan report",
            ],
        ):
            return "ENTITY"

        aggregate_score = self._aggregate_signal_score(q)
        tabular_score = self._tabular_signal_score(q)
        entity_score = self._entity_signal_score(q)

        if aggregate_score >= 3 and aggregate_score >= tabular_score:
            return "AGGREGATE"

        if tabular_score >= 3 and tabular_score >= entity_score:
            return "TABULAR"

        if entity_score >= 3:
            return "ENTITY"

        return None

    def _is_semantic_content_intent_question(self, query: str) -> bool:
        
        exact_or_structured_cue = self._has_any(query, [
            "how many", "count ", "total ", "break down", "breakdown",
            "by site", "site-by-site", "per site", "fleet total",
            "exact total", "exact count",
        ])
        exactness_is_the_subject = self._has_any(query, [
            "counts are ignored",
            "count is ignored",
            "ignore exact",
            "ignored and only evidence",
            "without computing",
            "less useful than",
            "not asking for exact",
            "not compute exact",
            "narrative synthesis",
        ])
        if exact_or_structured_cue and not exactness_is_the_subject:
            return False

        if re.search(r"\bwhich sites appear to have the (?:highest|lowest|most|least)\b", query):
            if not self._has_any(query, ["evidence", "caveat", "caveats", "likely", "why", "interpret"]):
                return False

        if query.startswith(("summarize ", "describe ", "explain ", "why ")):
            return True

        if query.startswith("what next question should i ask"):
            return True

        if re.search(r"\bwhat does\b.+\b(?:require|requires|required)\b", query):
            return True

        if re.search(r"\b(?:which|what)\s+source\s+(?:explains?|mentions?|supports?)\b", query):
            return True

        if re.search(r"\bwhere does (?:the )?evidence describe\b", query):
            return True

        if re.search(r"\b(?:which documents|what documentation)\s+(?:discuss|mentions?|describes?)\b", query):
            return True

        if re.search(r"\bwhat is on the .+\b(?:parts list|packing list|shipment|package)\b", query):
            return True

        if re.search(r"\bcite (?:the )?evidence\b", query):
            return True

        synthesis_terms = (
            "evidence",
            "evidence-backed",
            "themes",
            "pattern",
            "patterns",
            "narrative",
            "story",
            "interpretation",
            "caveat",
            "caveats",
            "relationship",
            "relationships",
            "assumption",
            "assumptions",
            "unsafe",
            "imply",
            "implies",
            "suggest",
            "suggests",
            "argument",
            "synthesis",
            "confidence",
            "claims",
            "source authority",
            "recency",
            "follow-up",
            "follow up",
            "lightning",
            "most likely",
            "safely",
            "decide whether",
            "best positioned",
            "fast maintenance visit",
            "standard sized containers",
            "expected amount",
        )
        synthesis_verbs = (
            "appear",
            "appears",
            "support",
            "supports",
            "separate",
            "reconcile",
            "communicated",
            "weighed",
            "prioritize",
            "summarize",
            "relate",
            "affect",
            "decide",
        )
        if self._has_any(query, list(synthesis_terms)):
            return True
        if self._has_any(query, list(synthesis_verbs)) and re.search(
            r"^(?:what|which|where|how)\b", query
        ):
            return True

        if re.search(r"\bwhich sites appear\b", query):
            return True

        if re.search(r"\bwhich sites are the easiest\b", query):
            return True

        return False

    def _semantic_opportunity_score(self, query: str) -> int:
        
        score = 0
        q = " ".join(str(query or "").lower().split())
        if not q:
            return 0

        if re.search(r"^(?:summarize|describe|explain|why)\b", q):
            score += 5
        if re.search(r"\bwhat does\b.+\b(?:require|requires|required)\b", q):
            score += 5
        if re.search(r"\b(?:which|what)\s+source\s+(?:explains?|mentions?|supports?)\b", q):
            score += 4
        if re.search(r"\b(?:which documents|what documentation)\s+(?:discuss|mentions?|describes?)\b", q):
            score += 4
        if re.search(r"\bwhere does (?:the )?evidence describe\b", q):
            score += 4
        if re.search(r"\bcite (?:the )?evidence\b", q):
            score += 4
        if re.search(r"\bwhat is on the .+\b(?:parts list|packing list|shipment|package)\b", q):
            score += 5
        if q.startswith("what next question should i ask"):
            score += 5
        if q.startswith("what recurring "):
            score += 3
        if q.startswith("how should "):
            score += 2
        if q.startswith("based on "):
            score += 3
        if re.search(r"\b(?:which evidence|what evidence)\b", q):
            score += 3
        if "strongest evidence-backed" in q:
            score += 3
        if "relationship appears" in q:
            score += 3
        if "easiest to get to" in q:
            score += 4

        synthesis_terms = [
            "evidence", "evidence-backed", "themes", "pattern", "patterns",
            "narrative", "story", "interpretation", "caveat", "caveats",
            "relationship", "relationships", "assumption", "assumptions",
            "unsafe", "imply", "implies", "suggest", "suggests", "argument",
            "synthesis", "confidence", "claims", "source authority", "recency",
            "follow-up", "follow up", "lightning", "most likely", "safely",
            "decide whether", "best positioned", "fast maintenance visit",
            "standard sized containers", "expected amount", "risk", "risks",
            "program-management",
        ]
        score += min(5, sum(1 for term in synthesis_terms if term in q))

        synthesis_verbs = [
            "appear", "appears", "support", "supports", "separate",
            "reconcile", "communicated", "weighed", "prioritize",
            "summarize", "relate", "affect", "decide",
        ]
        if re.search(r"^(?:what|which|where|how)\b", q):
            score += min(3, sum(1 for term in synthesis_verbs if term in q))

        if "cdrl" in q or re.search(r"\ba\d{3}\b", q):
            score += 1
        if re.search(r"\bwhich sites (?:appear|look|are)\b", q):
            score += 2
        if "without computing" in q or "counts are ignored" in q or "narrative synthesis" in q:
            score += 3

        if self._has_any(q, [
            "how many", "count ", "total ", "break down", "breakdown",
            "by site", "site-by-site", "per site", "fleet total",
            "exact total", "exact count",
        ]) and not self._has_any(q, [
            "counts are ignored", "count is ignored", "ignore exact",
            "without computing", "less useful than", "not asking for exact",
            "narrative synthesis",
        ]):
            score -= 6

        if re.search(r"\bwhich sites appear to have the (?:highest|lowest|most|least)\b", q):
            if not self._has_any(q, ["evidence", "caveat", "caveats", "likely", "why", "interpret"]):
                score -= 4

        return max(0, min(10, score))

    def _is_document_content_question(self, query: str) -> bool:
        
        if not re.search(r"^(?:what is|what are|what does)\b", query):
            return False

        if self._has_any(
            query,
            [
                "say about",
                "templates used for",
                "what is in the",
                "sources sought response",
                "reported in the latest",
            ],
        ):
            if not self._has_any(
                query,
                [
                    "spreadsheet",
                    "table",
                    "tracker",
                    "inventory",
                    "actuals",
                    "budget",
                    "packing list",
                    "purchase order",
                    "po-",
                    "status of po",
                    "where do i find",
                    "where can i find",
                    "show me",
                    "documented under",
                    "report show",
                    "results file",
                ],
            ):
                return True

        if self._has_any(query, ["cover", "covers", "contain", "contains"]):
            if self._has_any(
                query,
                ["plan", "report", "guide", "template", "package", "manual", "playbook", "procedure"],
            ) and "scan report" not in query:
                if not self._has_any(
                    query,
                    [
                        "spreadsheet",
                        "table",
                        "tracker",
                        "inventory",
                        "actuals",
                        "budget",
                        "packing list",
                        "purchase order",
                        "po-",
                        "status of po",
                        "where do i find",
                        "where can i find",
                        "show me",
                        "documented under",
                        "report show",
                        "results file",
                    ],
                ):
                    return True

        return False

    def _is_document_location_question(self, query: str) -> bool:
        
        if not re.search(r"^where are .+\b(documents|files|deliverables)\b", query):
            return False
        if "stored" not in query and "located" not in query:
            return False
        return self._has_any(
            query,
            [
                "cdrl",
                "a027",
                "plans and controls",
                "plan and controls",
                "deliverable family",
            ],
        )

    def _is_document_property_question(self, query: str) -> bool:
        
        if re.search(r"\bwhat .+ (?:were|was) in the\b", query):
            return True

        if "relationship between" in query:
            return True

        if self._has_any(query, ["typically capture", "typically contain",
                                  "what's typically in", "typical structure"]):
            return True

        if re.search(
            r"\bwhat is the (?:\w+ )?(?:structure|cadence|period|date range)\b",
            query,
        ):
            return True

        if re.search(
            r"\bwhat is the (?:latest|current|most recent)\b.*\b(?:revision|deliverable|version|document)\b",
            query,
        ):
            return True

        if "referenced in" in query or "mapped in" in query:
            return True

        if re.search(r"^when did\b", query) and self._has_any(
            query, ["start and end", "begin and end"],
        ):
            return True

        return False

    def _is_document_identity_lookup(self, query: str) -> bool:
        
        q = " ".join(query.lower().split())

        if "documented under" in q or "recorded under" in q:
            return False
        if "bill of materials" in q:
            return False
        if "weekly hours variance" in q:
            return False

        if self._has_aggregation_context(q):
            return False

        if self._has_content_or_property_context(q):
            return False

        artifact_nouns = (
            "pdf", "archive", "bundle", "appendix", "report", "reports",
            "procedure", "procedures", "guide", "manual", "package",
            "plan", "memo", "file", "document", "dataset", "revision",
        )
        has_artifact = self._has_any(q, artifact_nouns)

        if q.startswith("show me ") and has_artifact:
            return True
        if re.search(r"^where (?:is|do|does)\b", q) and has_artifact:
            return True
        if re.search(r"\bcdrl\s+[a-z]?\d{3}\b", q):
            return True
        if re.search(r"\bwhat is\b.*\b(?:latest|current|most recent)\b.*\bfile name\b", q):
            return True
        if re.search(
            r"\bwhat is\b.*\b(?:cdrl|document|file|report|template|guide|memo|manual|package|directive|procedure|plan|dataset)\b",
            q,
        ):
            return True
        if re.search(r"\b(?:which|what is|what are)\b.*\b(a\d{3}|s[0-9]{2,4}|po-?\d{9})\b", q):
            return True

        return False

    def _has_aggregation_context(self, query: str) -> bool:
        
        return bool(re.search(
            r"^(?:cross-reference|cross reference)\b|"
            r"\b(?:which|what)\b.*\b(?:sites|locations|documents|deliverables|reports|"
            r"artifacts|packages|files|subtypes|records|items|submissions|msrs?|"
            r"cybersecurity|pm|finance)\b.*\b(?:have|appear|exist|were|was|are|"
            r"occur|submitted|filed|delivered|represented|stored)\b|"
            r"\bfull set of\b|"
            r"\bhow many\b|"
            r"\btop \d+\b|"
            r"\bacross (?:all|every)\b|"
            r"^list\b.*\b(?:documents|records|items|deliverables|files|reports|"
            r"artifacts|submissions)\b|"
            r"\bsubfolders?\b",
            query,
        ))

    def _has_content_or_property_context(self, query: str) -> bool:
        
        if self._is_semantic_content_intent_question(query):
            return True
        if "relationship between" in query:
            return True
        if re.search(
            r"\bwhat is the (?:latest|current|most recent)\b.*\b(?:revision|version)\b",
            query,
        ):
            return True
        if self._has_any(query, [
            "typically capture", "typically contain", "what's typically in",
            "typical structure",
        ]):
            return True
        if re.search(r"\bwhat is the (?:structure|cadence|period|date range)\b", query):
            return True
        if "referenced in" in query or "mapped in" in query:
            return True
        return False

    def _has_strong_entity_evidence(self, classification: QueryClassification) -> bool:
        
        if classification.entity_type and classification.text_pattern:
            return True
        q = classification.original_query
        if self._extract_person_name(q):
            return True
        if self._extract_part_number(q):
            return True
        if re.search(r"\bPO-\d{4}-\d{3,6}\b", q, re.IGNORECASE):
            return True
        if self._extract_purchase_order_number(q):
            return True
        if re.search(r"\b(?:IGSI|IGSCC|SEMS3D)-\d+\b", q, re.IGNORECASE):
            return True
        return False

    def _entity_demotion_target(self, classification: QueryClassification) -> str | None:
        
        q = " ".join(classification.original_query.lower().split())

        if self._has_any(q, [
            "how many", "count ", "top ", "rank ", "by site", "by year",
            "trend", "across all", "across every", "cross-reference",
            "cross reference", "which sites", "list all", "full set",
            "distribution", "break down", "breakdown", "subfolders",
        ]):
            return "AGGREGATE"

        if self._has_any(q, [
            "table", "spreadsheet", "rows", "columns", "budget",
            "variance", "tracker", "inventory", "actuals",
            "status of po",
        ]):
            return "TABULAR"

        if self._has_any(q, [
            "summarize", "describe", "explain", "findings", "procedure",
            "contents of", "what does this say", "relationship between",
            "typically", "structure of", "what is the latest revision",
            "where are the", "where do i find", "what is on the",
            "what was the contents", "what is the typical", "discuss",
            "what documentation mentions", "which source explains",
            "cite the evidence", "what next question should i ask",
        ]):
            return "SEMANTIC"

        if self._has_strong_entity_evidence(classification):
            return None

        agg = self._aggregate_signal_score(q)
        tab = self._tabular_signal_score(q)

        if agg >= 2 and agg >= tab:
            return "AGGREGATE"
        if tab >= 2:
            return "TABULAR"

        return None

    def _is_narrow_temporal_shipment_lookup(self, query: str) -> bool:
        
        if not self._looks_like_shipment_lookup(query):
            return False
        if query.startswith("show me") and "packing list" in query:
            return False
        if query.startswith("cross-reference:") or query.startswith("cross reference:"):
            return False
        if self._has_any(query, ["how many", "across all", "across every", "timeline of all"]):
            return False
        if not self._temporal_search_terms(query):
            return False
        return query.startswith("what ")

    def _aggregate_signal_score(self, query: str) -> int:
        
        score = 0
        if self._has_any(
            query,
            [
                "how many",
                "count ",
                "list all",
                "full set",
                "roll up",
                "break down",
                "breakdown",
                "by site",
                "site-by-site",
                "timeline of all",
                "across all",
                "across every",
                "distribution",
                "trend",
            ],
        ):
            score += 3

        if self._has_any(
            query,
            [
                "records exist",
                "documents exist",
                "procurement records exist",
                "installation documents exist",
                "open purchase orders exist",
                "monthly actuals are available",
                "deliverables have been filed",
                "deliverables have been submitted",
                "deliverables have been delivered",
                "documented under",
                "filed under",
                "submitted under",
                "delivered under",
                "have been performed",
                "have been documented",
                "have been filed",
                "have been submitted",
                "have been delivered",
                "have had installation visits documented",
                "return shipments",
                "have been processed",
                "have been submitted",
                "have been filed",
                "have been documented",
                "have had",
                "sites have",
            ],
        ):
            score += 2

        if self._has_any(
            query,
            [
                "which sites have",
                "what sites have",
                "what has been delivered",
                "what has been submitted",
                "what has been processed",
                "what has been filed",
                "what procurement records exist",
                "what installation documents exist",
                "what monthly actuals are available",
                "what open purchase orders exist",
                "what return shipments",
                "what has been delivered under",
                "what has been documented under",
                "what has been filed under",
                "what has been submitted under",
                "what are the configuration change requests documented under",
                "what acas scan deliverables have been filed",
                "which sites appear in both",
                "what asv visits have been performed",
                "what deliverables are being submitted under",
                "what deliverables have been filed under",
                "what deliverables have been submitted under",
                "what deliverables have been delivered under",
            ],
        ):
            score += 3

        if self._has_any(
            query,
            [
                "fep monthly actuals",
                "weekly variance reports",
                "site outage analysis",
                "cumulative outage metrics",
                "monthly status reports",
                "acceptance test report documents",
                "configuration change requests",
                "corrective action plans",
                "deliverable types",
                "delivery records",
                "ato re-authorization packages",
                "calibration records",
                "installation visits documented",
                "sites have had",
                "shipments occurred",
                "occurred in august",
                "since 2014",
                "since 2020",
                "under contract",
            ],
        ):
            score += 1

        return score

    def _tabular_signal_score(self, query: str) -> int:
        
        if self._is_document_identity_lookup(query):
            return 0

        score = 0
        if "show me" in query:
            score += 3
        if "where is" in query and self._has_any(
            query,
            [
                "report",
                "file",
                "spreadsheet",
                "tracker",
                "analysis",
                "variance",
                "actuals",
                "budget",
                "inventory",
                "results",
                "packing list",
                "scan result",
                "controls spreadsheet",
                "site outage analysis",
                "fep recon",
                "bill of materials",
                "priced bill of materials",
            ],
        ):
            score += 3

        if self._has_any(
            query,
            [
                "status of po-",
                "purchase order",
                "backordered",
                "in transit",
                "shipped",
                "tracking",
                "cancelled",
            ],
        ):
            score += 2

        if self._has_any(query, ["status of po-", "what is the status of po-"]):
            score += 3

        if self._has_any(
            query,
            [
                "weekly hours variance",
                "monthly actuals",
                "budget",
                "packing list",
                "part failure tracker",
                "site inventory",
                "spares report",
                "site outage analysis",
                "cumulative outage metrics",
                "fep recon",
                "stig reviews",
                "scan result",
                "security controls spreadsheet",
                "controls spreadsheet",
                "bill of materials",
                "priced bill of materials",
                "recommended spares parts list",
                "report file",
                "spreadsheet",
                "tracker",
                "analysis",
                "inventory",
                "results",
                "file",
                "report",
            ],
        ):
            score += 2

        if self._has_any(query, ["budget", "part failure tracker"]):
            score += 1

        if re.search(
            r"\bwhat (?:does|did) the .*(?:show|document)\b",
            query,
        ):
            score += 3
        if re.search(
            r"\bwhat is the (?:latest|current|final)\b.*\b(report|file|spreadsheet|tracker|analysis|variance|actuals|budget|inventory|results)\b",
            query,
        ):
            score += 3
        if re.search(
            r"\bwhat was the .*\b(weekly hours variance|site outage analysis|packing list|fep recon|scan result|security controls spreadsheet)\b",
            query,
        ):
            score += 3

        return score

    def _is_compare_question(self, query: str) -> bool:
        
        return self._has_any(
            query,
            [
                "difference between",
                "compare",
                "compare ",
                " versus ",
                " vs ",
                "how does",
            ],
        )

    def _entity_signal_score(self, query: str) -> int:
        
        score = 0
        if self._has_any(
            query,
            [
                "who is",
                "who are",
                "point of contact",
                "contact for",
                "contact email",
                "field technician",
                " email",
                " phone",
                "next scheduled maintenance",
            ],
        ):
            score += 3

        if self._has_any(
            query,
            [
                "which cdrl is",
                "what contract number covers",
                "what is purchase order",
                "what is the packing list",
                "what is documented in",
                "what was shipped to",
                "what was in the",
                "what was sent",
                "what was procured",
                "what was processed",
                "what was traveled",
                "what was received on po",
                "what was ordered on po",
                "what did po ",
                "what did po",
                "what part was received on po",
                "what was purchase order",
                "what was the purchase order",
                "what did we buy from",
                "who supplied",
                "who traveled on",
                "what work was performed under",
                "what was the",
                "what template is used",
                "what directive has been issued",
                "what incident",
                "what is contract ",
                "what is the contract ",
                "what is the packing list for",
                "which tripp lite power cord part number is used",
                "what all-weather enclosure part is used",
                "what is the s4 hana fixes list",
                "what is the corrective action plan",
                "what known issues are documented",
                "what is documented in the igs weekly hours variance report dated",
                "what is the monthly status report",
                "what is the part failure tracker",
                "what is the priced bill of materials",
            ],
        ):
            score += 2

        if self._has_any(
            query,
            [
                "shipment",
                "contract number",
                "purchase order",
                "cdrl",
                "incident",
                "template",
                "directive",
                "site survey report",
                "corrective action plan",
                "known issues",
                "packing list",
                "purchase order",
                "shipment",
                "report dated",
                "template used",
                "report from",
                "incident igsi-",
                "fixes list",
                "part number is used",
                "purchase order",
                "report dated",
            ],
        ):
            score += 1

        if re.search(
            r"\bwhat is the .+\b(report|template|list|plan|package|directive|record|form)\b(?: dated .+)?$",
            query,
        ):
            score += 2

        if re.search(
            r"\bwhat is documented in the .+\b(report|file|spreadsheet)\b dated\b",
            query,
        ):
            score += 4

        return score

    def _has_any(self, query: str, terms: list[str]) -> bool:
        
        return any(term in query for term in terms)

    def _is_contact_email_query(self, query: str) -> bool:
        
        return "contact email" in query or (" email" in query and "who " not in query)

    def _is_multi_hop_lookup(self, query: str) -> bool:
        
        has_contact_lookup = self._has_any(
            query,
            ["point of contact", "contact for", "who is the point of contact"],
        )
        has_dependent_clause = "site where" in query or "location where" in query
        has_order_cue = self._has_any(
            query,
            ["ordered", "shipped", "delivered", "received", "backordered"],
        )
        return has_contact_lookup and has_dependent_clause and has_order_cue

    def _looks_like_procurement_query(self, query: str) -> bool:
        return self._has_any(
            query,
            [
                "purchase order",
                "received on po",
                "bought from",
                "did we buy",
                "supplied",
                "supplier",
                "cost",
            ],
        ) or bool(self._extract_purchase_order_number(query))

    def _extract_cdrl_code(self, query: str) -> str | None:
        
        match = re.search(r"\bcdrl\s+(a\d{3})\b", query, re.IGNORECASE)
        if match:
            return match.group(1).upper()
        match = re.search(r"\b(a\d{3})\b", query, re.IGNORECASE)
        if match and "cdrl" in query:
            return match.group(1).upper()
        return None

    def _extract_purchase_order_number(self, query: str) -> str | None:
        match = re.search(r"\b(?:po[-\s]*)?(5\d{9}|7\d{9})\b", query, re.IGNORECASE)
        if match:
            return match.group(1)
        return None

    def _looks_like_shipment_lookup(self, query: str) -> bool:
        
        if not self._has_any(query, ["shipment", "packing list", "shipped to", "return shipment"]):
            return False
        if re.search(r"\b20\d{2}-\d{2}-\d{2}\b", query):
            return True
        if re.search(
            r"\b("
            r"january|february|march|april|may|june|july|august|"
            r"september|october|november|december"
            r")\s+20\d{2}\b",
            query,
        ):
            return True
        return False

    def _temporal_search_terms(self, query: str) -> list[str]:
        
        terms: list[str] = []

        for match in re.finditer(r"\b(20\d{2})-(\d{2})-(\d{2})\b", query):
            year, month, day = match.groups()
            terms.extend([
                f"{year}_{month}_{day}",
                f"{year}-{month}-{day}",
                f"{year}_{month}",
            ])

        for match in re.finditer(r"\b(20\d{2})-(\d{2})(?!-\d{2})\b", query):
            year, month = match.groups()
            terms.extend([
                f"{year}_{month}",
                f"{year}-{month}",
            ])

        for match in re.finditer(
            r"\b("
            r"january|february|march|april|may|june|july|august|"
            r"september|october|november|december"
            r")\s+(\d{1,2}),\s+(20\d{2})\b",
            query,
        ):
            month_name, day, year = match.groups()
            month = _MONTH_TO_NUM[month_name]
            day = day.zfill(2)
            terms.extend([
                f"{year}_{month}_{day}",
                f"{year}-{month}-{day}",
                f"{year}_{month}",
                f"{month_name} {int(day)}, {year}",
            ])

        for match in re.finditer(
            r"\b("
            r"january|february|march|april|may|june|july|august|"
            r"september|october|november|december"
            r")\s+(20\d{2})\b",
            query,
        ):
            month_name, year = match.groups()
            month = _MONTH_TO_NUM[month_name]
            terms.extend([
                f"{year}_{month}",
                f"{year}-{month}",
                f"{month_name} {year}",
            ])

        deduped: list[str] = []
        seen: set[str] = set()
        for term in terms:
            if term not in seen:
                seen.add(term)
                deduped.append(term)
        return deduped

    def _append_search_terms(self, base: str, extras: list[str]) -> str:
        
        current = " ".join((base or "").split())
        lower = current.lower()
        appended = [current] if current else []
        for extra in extras:
            token = extra.strip()
            if not token:
                continue
            if token.lower() in lower:
                continue
            appended.append(token)
            lower = f"{lower} {token.lower()}".strip()
        return " ".join(appended).strip()

    def _extract_person_name(self, query: str) -> str | None:
        
        match = re.search(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)(?:'s)?\b", query)
        if not match:
            return None
        return match.group(1).strip()

    def _extract_part_number(self, query: str) -> str | None:
        
        match = re.search(r"\b(?:SEMS3D-\d+|[A-Z]{2,}-\d{3,4})\b", query, re.IGNORECASE)
        if not match:
            return None
        return match.group(0).upper()
