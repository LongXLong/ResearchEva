"""Source context and evidence-backed correction of coarse paper capabilities."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import re

from fidelity_eva.system_ir import SystemEvidence

CONTRACT_FIELDS = ('name', 'purpose', 'inputs', 'main_behavior', 'outputs', 'required_conditions')


def add_grounding_context(description, spans):
    """Offer nearby and relevant source separately from a candidate's citations."""
    sentences = [s for s in spans if getattr(s, 'kind', 'sentence') == 'sentence']
    by_span = {e.span_id: e for e in description.evidence}
    by_evidence = {e.evidence_id: e for e in description.evidence}
    used = set(by_evidence)
    positions = {s.span_id: i for i, s in enumerate(sentences)}
    for function in [*description.functions, *description.pending_functions]:
        terms = set(re.findall(r'[a-z]{3,}', ' '.join([function.name, function.purpose, *function.main_behavior]).lower()))
        cited = {by_evidence[r].span_id for r in function.evidence_ids if r in by_evidence}
        neighbors = {j for sid in cited if sid in positions
                     for j in (positions[sid] - 1, positions[sid] + 1) if 0 <= j < len(sentences)}
        ranked = sorted(enumerate(sentences), key=lambda row: (
            -len(terms & set(re.findall(r'[a-z]{3,}', row[1].text.lower()))),
            -(row[0] in neighbors), row[0]))
        chosen = [s for _, s in ranked if s.span_id not in cited][:3]
        for span in chosen:
            evidence = by_span.get(span.span_id)
            if evidence is None or evidence.quote != span.text:
                ordinal = len(used) + 1
                while f'CTX{ordinal:04d}' in used:
                    ordinal += 1
                eid = f'CTX{ordinal:04d}'
                evidence = SystemEvidence(eid, 'paper_quote', span.section_label, span.text,
                                          source_hash=span.source_sha256, directly_observed=True,
                                          span_id=span.span_id, quote=span.text)
                used.add(eid)
                description.evidence.append(evidence)
                by_span[span.span_id] = evidence
            if evidence.evidence_id not in function.context_evidence_ids:
                function.context_evidence_ids.append(evidence.evidence_id)


def parse_grounding(rows, known, offered, caveats):
    decisions = []
    seen = set()
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        fid, status = row.get('function_id'), row.get('status')
        refs = row.get('evidence_ids', [])
        valid = (fid in known and fid not in seen and status in {'supported', 'revised', 'unresolved'}
                 and isinstance(row.get('reason'), str) and row['reason'].strip()
                 and isinstance(refs, list) and all(isinstance(r, str) and r in offered for r in refs))
        contract = row.get('contract', {})
        if status != 'unresolved':
            valid = valid and bool(refs)
        if status == 'revised':
            valid = valid and isinstance(contract, dict) and all(
                isinstance(contract.get(key), str) and contract[key].strip() if key in {'name', 'purpose'}
                else isinstance(contract.get(key), list) and all(isinstance(v, str) for v in contract[key])
                for key in CONTRACT_FIELDS)
        if not valid:
            caveats.append(f'ignored invalid paper grounding decision for {fid}')
            continue
        seen.add(fid)
        decisions.append({'function_id': fid, 'status': status, 'reason': row['reason'],
                          'evidence_ids': list(dict.fromkeys(refs)),
                          **({'contract': {k: deepcopy(contract[k]) for k in CONTRACT_FIELDS}} if status == 'revised' else {})})
    return decisions


def apply_grounding(description, decisions):
    """Apply reviewed contracts; unsupported candidates stay explicitly pending."""
    by_id = {f.function_id: f for f in [*description.functions, *description.pending_functions]}
    known_evidence = {e.evidence_id for e in description.evidence if e.quote}
    caveats = []
    for decision in parse_grounding(decisions, set(by_id), known_evidence, caveats):
        function = by_id[decision['function_id']]
        before = asdict(function)
        if decision['status'] == 'unresolved':
            function.evidence_status = 'needs_review'
        else:
            if decision['status'] == 'revised':
                for key, value in decision['contract'].items():
                    setattr(function, key, deepcopy(value))
            function.evidence_ids = list(decision['evidence_ids'])
            function.evidence_status = 'supported'
            function.unavailable_evidence_ids = []
            if function in description.pending_functions:
                description.pending_functions.remove(function)
                description.functions.append(function)
        description.grounding_audit.append({'decision': deepcopy(decision), 'before': before, 'after': asdict(function)})
    description.caveats.extend(caveats)
