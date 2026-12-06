"""OpenAI-compatible novelty judge; credentials stay in the scoring process."""
from __future__ import annotations
import json
import re
import time

import requests

from .constants import PROMPT_VERSION


class JudgeRequestError(RuntimeError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class JudgeParseError(ValueError):
    def __init__(self, message, raw_text=""):
        super().__init__(message)
        self.raw_text = raw_text


class ModelConfigChanged(ValueError):
    """The model endpoint resolved at execution differs from the frozen binding."""

    code = "model_config_changed"


SCALE = """Rating scale (choose only 0/25/50/75/100):
P Problem novelty (weight 20%):
0 The research problem, objectives, and key constraints match prior work.
25 The subject or application changes without substantive changes in research requirements.
50 A substantive subproblem, objective, or constraint extends an existing problem.
75 The problem definition changes substantially, with specific new requirements not directly covered by prior formulations.
100 Sufficient neighboring comparison evidence supports an independent problem definition beyond subject/scenario substitution or local extension.
M Method novelty (weight 50%):
0 The core technical mechanism matches an existing solution.
25 Parameters, configurations, or local implementation change while the core mechanism remains unchanged.
50 A substantive local mechanism improves, but the main solution path follows an existing approach.
75 The core mechanism or several key stages change substantially, with an explanation of the distinct solution path.
100 Sufficient comparison evidence supports a different core technical principle or methodological framework beyond local replacement, configuration changes, or routine assembly.
R Contribution relation novelty (weight 30%):
0 The same problem-solution contribution relation has an explicit precedent.
25 An existing relation is directly reused with routine adaptation.
50 An existing method addresses a different problem through nontrivial adaptation, producing a distinct contribution.
75 Existing elements form a new interaction and a distinct solution path beyond simple addition or direct transfer.
100 Sufficient comparison evidence supports a new principle connecting problems and solutions beyond direct reuse or local extension of known relations.
Choose the highest tier fully supported by evidence. Do not inflate ratings under uncertainty. Return null when even the existence of a difference cannot be established; never substitute zero for unknown.
For non-direct relations, including novel_combination, absence of a direct edge does not determine a tier. Prefer one-endpoint neighboring edges in relation_anchors; compare the problems historically addressed by the method and the methods historically used for the problem. Put edge IDs in comparison_ids and their catalog evidence IDs in reference_evidence_ids.
Direct reuse without substantive adaptation scores 25. Verifiable nontrivial adaptation or a bridging mechanism scores 50. A new interaction mechanism demonstrated by the target paper, with neighboring edges showing that prior cited combinations did not couple the elements in this way, scores 75.
If both endpoints are unmatched or one-endpoint neighbors are unavailable, compare the closest historical combinations in fallback_neighbor_edge_ids. Rate substantive relational differences. Cap R at 75 when the upstream relation is unresolved. If the fallback list is empty, use directly evidenced nearest edges in candidate_edges.
If neither endpoint neighbors nor nearest neighbors establish relational differences, return R=null and identify the evidence gap. Missing anchors do not justify 100.
Diagnosing defects or proposing future controls does not by itself justify 75/100 when target evidence does not establish completed implementation and validation.
The same evidence may support multiple dimensions, but explain each criterion separately. Performance gains and experiment counts do not increase novelty scores.
When the upstream relation remains unresolved, archived contribution edges may still support R assessment."""

OUTPUT_CONTRACT = """Return one JSON object, without Markdown:
{
  "P": {"score": 0|25|50|75|100|null, "comparison_ids": ["..."],
        "shared_content": "...", "essential_differences": "...",
        "target_evidence_ids": ["T1"],
        "reference_evidence_ids": ["R1"],
        "justification": "...", "next_tier_reason": "..."},
  "M": {...}, "R": {"implemented_and_validated": true|false, ...},
  "overall_note": "..."
}
Constraints:
- R must include Boolean implemented_and_validated. Set true only if the core problem-solution contribution relation is implemented in this paper and validated by actual experiments. Set false for diagnosis alone, tool defects, negative results, attribution analysis, or a core repair/control mechanism deferred to future work or reruns.
- comparison_ids may contain only leaf_id, edge_id, or paper_id values present in the input.
- Use only catalog evidence IDs. Reference evidence must belong to comparison_ids for the corresponding dimension.
- Dimensions locked to null in locked_dimensions must remain null; score other dimensions independently.
- Write shared_content, essential_differences, justification, next_tier_reason, and overall_note in English.
- Every numerical rating requires comparison_ids, target_evidence_ids, reference_evidence_ids, shared_content, essential_differences, and justification. Ratings below 100 also require next_tier_reason.
- For score=null, other explanation fields may be simplified, but explain why the score is unknown. Do not invent papers, DOIs, nodes, edges, or quotations.
- Do not output credentials, private reasoning, or a final aggregate score."""


def build_prompt(payload: dict) -> str:
    return ("You independently assess novelty using the rating scale. Use only the supplied archived material; do not browse or supplement evidence from memory.\n"
            f"Scale version novelty-scale-1.1.0; prompt version {PROMPT_VERSION}.\n{SCALE}\n"
            "Assess the main contribution in target_contribution; do not select a different contribution.\n"
            "Input material:\n" + json.dumps(payload, ensure_ascii=False, indent=1) + "\n" + OUTPUT_CONTRACT)


def repair_prompt(payload: dict, previous: dict, error: str) -> str:
    return ("The previous response failed schema or reference validation: " + error + "\nRepair only format and references; do not alter evidence or introduce IDs absent from the input.\n"
            "Input material:\n" + json.dumps(payload, ensure_ascii=False) + "\nPrevious response:\n"
            + json.dumps(previous, ensure_ascii=False) + "\n" + OUTPUT_CONTRACT)


def _content(response: dict) -> str:
    choices = response.get("choices") if isinstance(response, dict) else None
    if not choices:
        raise ValueError("Model response is missing choices")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Model response content is empty")
    return content


def parse_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("Model response contains no JSON object")
    value = json.loads(text[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model response JSON is not an object")
    return value


class OpenAICompatJudge:
    def __init__(self, *, base_url: str, model: str, api_key: str = "", timeout: int = 300):
        if not base_url or not model:
            raise ValueError("Novelty scoring model lacks an endpoint or model name")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    @property
    def endpoint(self) -> str:
        return self.base_url if self.base_url.endswith("/chat/completions") else self.base_url + "/chat/completions"

    def _request(self, prompt: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
        if self.model.lower().startswith("spark-x"):
            body["thinking"] = {"type": "disabled"}
        for attempt in range(3):
            try:
                response = requests.post(self.endpoint, headers=headers, timeout=self.timeout, json=body)
                if not response.ok:
                    status = response.status_code
                    if status in {429, 502, 503, 504} and attempt < 2:
                        time.sleep((2, 5)[attempt])
                        continue
                    raise JudgeRequestError(f"HTTP {status}", status)
                raw = response.text
                try:
                    return parse_json_object(_content(response.json()))
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    raise JudgeParseError("Could not parse model response", raw) from exc
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt < 2:
                    time.sleep((2, 5)[attempt])
                    continue
                raise JudgeRequestError("Connection timed out or failed") from exc
            except requests.RequestException as exc:
                raise JudgeRequestError("Model request failed") from exc

    def judge(self, payload: dict) -> dict:
        return self._request(build_prompt(payload))

    def repair(self, payload: dict, previous: dict, error: str) -> dict:
        return self._request(repair_prompt(payload, previous, error))


def safe_model_label(role: dict) -> dict:
    """A non-sensitive record; never includes the key value."""
    return {
        "used": True,
        "role": role.get("role"),
        "label": role.get("label"),
        "model": role.get("model"),
        "base_url": role.get("base_url"),
        "source": role.get("source"),
        "credential_id": role.get("credential_id"),
        "credential_name": role.get("credential_name"),
        "prompt_version": PROMPT_VERSION,
    }
