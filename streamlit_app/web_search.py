import json
from typing import Any, Dict, List, Optional, Tuple
import requests


class PerplexityWebRetriever:
    """
    Live web retrieval using Perplexity Chat Completions.

    We use:
      - response_format=json_schema for structured evidence extraction
      - search_results returned by the API for visible sources
      - optional search_domain_filter to bias toward official docs/release notes
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.perplexity.ai",
        timeout_s: int = 60,
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    @staticmethod
    def _json_schema() -> Dict[str, Any]:
        # Keep schema simple and strict (best for structured outputs).
        return {
            "type": "object",
            "properties": {
                "query_rewrite": {"type": "string"},
                "quick_takeaways": {"type": "array", "items": {"type": "string"}},
                "evidence": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source_index": {"type": "integer", "minimum": 0},
                            "snippet": {"type": "string"},
                            "tag": {
                                "type": "string",
                                "enum": [
                                    "breaking_change",
                                    "deprecation",
                                    "pricing_limits",
                                    "new_feature",
                                    "bug_fix",
                                    "security",
                                    "release_note",
                                    "docs_update",
                                    "other",
                                ],
                            },
                        },
                        "required": ["source_index", "snippet", "tag"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["query_rewrite", "quick_takeaways", "evidence"],
            "additionalProperties": False,
        }

    def retrieve(
        self,
        *,
        question: str,
        stack_profile: str,
        recency: str = "month",         # day | week | month | year
        search_mode: str = "web",       # web | academic | sec (best-effort)
        max_evidence: int = 18,
        domain_filters: Optional[List[str]] = None,
        temperature: float = 0.2,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        system = (
            "You are ModelOps Radar, an AI tooling change intelligence assistant.\n"
            "Use LIVE WEB SEARCH.\n"
            "Return ONLY JSON matching the schema.\n"
            "Rules:\n"
            "- Evidence snippets must be short, factual, and traceable to sources.\n"
            "- For each evidence item, set source_index to the index in search_results.\n"
            "- Do NOT invent URLs or cite sources outside search_results.\n"
        )

        user = (
            "Task: Identify recent changes that may affect an LLM/GenAI production stack.\n\n"
            f"Stack profile:\n{stack_profile}\n\n"
            f"Question:\n{question}\n\n"
            f"Time filter: {recency}\n"
            f"Return up to {max_evidence} evidence snippets.\n"
            "Prioritize: breaking changes, deprecations, pricing/limits updates, SDK API changes, and important docs updates."
        )

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "search_mode": search_mode,
            "search_recency_filter": recency,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": self._json_schema()},
            },
        }

        if domain_filters:
            payload["search_domain_filter"] = domain_filters

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
        if resp.status_code >= 400:
            raise RuntimeError(f"Perplexity API error {resp.status_code}: {resp.text}")

        raw = resp.json()
        content = raw.get("choices", [{}])[0].get("message", {}).get("content", "{}")

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            raise RuntimeError(f"Perplexity returned non-JSON content:\n{content}")

        search_results = raw.get("search_results", []) or []
        return parsed, search_results, raw
