# SPDX-License-Identifier: Apache-2.0
"""Strict row-bound field references;no model-quote repair or semantic approval."""

import hashlib
import json


ORIGIN = "tool_resolved_immutable_source_field_reference"
FIELDS = ("prompt", "mid_prompt", "dense_prompt")


class EvidenceReferenceError(ValueError):
    pass


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def wire_template():
    text, boolean = {"type": "string"}, {"type": "boolean"}

    def obj(properties):
        return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)

    generation = obj(dict(
        prompt=text, wh_ratio=text, requires_source_review=boolean,
        missing_facts=dict(type="array", items=text),
        fact_bindings=dict(type="array", minItems=1, maxItems=32, items=obj(dict(
            caption_fact=text, source_field_ids=dict(
                type="array", minItems=1, maxItems=3, items=dict(type="string")
            ),
        ))),
    ))
    audit = obj(dict(
        verdict=dict(type="string", enum=["pass", "revise", "review"]),
        issues=dict(type="array", items=text), actual_narrative_language=text,
        factual_preservation=boolean, literals_preserved=boolean, framing_preserved=boolean,
        alpha_background_correct=boolean, missing_archival_facts=boolean,
        reference_entailment=boolean,
    ))
    return dict(generation_result=generation, audit_result=audit)


def validate_source(packet):
    fields = packet["source_fields"]
    original = dict(fields, category=packet["category"], subcategory=packet["subcategory"])
    actual = hashlib.sha256(json.dumps(
        original, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    if actual != packet["full_five_field_source_sha256"]:
        raise EvidenceReferenceError("Immutable original source row hash changed.")
    expected_ids, hashes = {}, {}
    for field in FIELDS:
        value = fields.get(field)
        if isinstance(value, str) and value.strip():
            expected_ids[field] = f"p{packet['production_index']:04d}:{field}"
            hashes[field] = digest(value)
    if packet["source_field_ids"] != expected_ids or packet["source_field_sha256"] != hashes:
        raise EvidenceReferenceError("Immutable source field table changed.")
    if not expected_ids:
        raise EvidenceReferenceError("No nonempty original field exists.")
    return {reference: field for field, reference in expected_ids.items()}


def resolve_candidate(packet, wire):
    table = validate_source(packet)
    required = {"prompt", "wh_ratio", "requires_source_review", "missing_facts", "fact_bindings"}
    if set(wire) != required:
        raise EvidenceReferenceError("Unknown/missing wire fields;no quote fallback is allowed.")
    if not isinstance(wire["prompt"], str) or not wire["prompt"].strip():
        raise EvidenceReferenceError("Empty caption.")
    if not isinstance(wire["requires_source_review"], bool) or not isinstance(wire["missing_facts"], list):
        raise EvidenceReferenceError("Invalid source review wire.")
    if not isinstance(wire["wh_ratio"], str) or any(not isinstance(value, str) for value in wire["missing_facts"]):
        raise EvidenceReferenceError("Invalid framing or source-review entries.")
    bindings = wire["fact_bindings"]
    if not isinstance(bindings, list) or not 1 <= len(bindings) <= 32:
        raise EvidenceReferenceError("Empty/oversized fact reference list.")
    normalized, audit_bindings = [], []
    for group, binding in enumerate(bindings):
        if set(binding) != {"caption_fact", "source_field_ids"}:
            raise EvidenceReferenceError("Unknown binding fields;model-copied quotes are forbidden.")
        fact, references = binding["caption_fact"], binding["source_field_ids"]
        if not isinstance(fact, str) or not fact.strip():
            raise EvidenceReferenceError("Empty caption fact.")
        if not isinstance(references, list) or not 1 <= len(references) <= 3:
            raise EvidenceReferenceError("Empty/invalid source references.")
        if any(not isinstance(ref, str) or ref not in table for ref in references):
            raise EvidenceReferenceError("Unknown,cross-row or empty source field reference.")
        if len(set(references)) != len(references):
            raise EvidenceReferenceError("Duplicate evidence reference.")
        names = []
        for reference in references:
            field = table[reference]
            names.append(field)
            normalized.append(dict(
                caption_fact=fact, source_field=field, source_quote=packet["source_fields"][field],
                source_field_reference=reference, source_field_sha256=packet["source_field_sha256"][field],
                source_id=packet["id"], reference_group=group, evidence_origin=ORIGIN,
                model_copied_quote=False,
            ))
        audit_bindings.append(dict(
            caption_fact=fact, source_fields=names, source_field_ids=references,
            evidence_origin=ORIGIN, model_copied_quote=False,
        ))
    candidate = {key: value for key, value in wire.items() if key != "fact_bindings"}
    return dict(candidate, fact_bindings=normalized), dict(candidate, fact_bindings=audit_bindings)
