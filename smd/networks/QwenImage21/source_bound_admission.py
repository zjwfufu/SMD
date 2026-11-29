# SPDX-License-Identifier: Apache-2.0
"""Hash-bound source-aware Chinese admission; does not authorize training.

``verified_language_review`` indexes a pinned JSONL(.gz) condition ledger once
at the existing approval gate. Rows contain only a
``qwen_image_21.source_bound_language_evidence.v1`` identity/hash reference.
The ledger retains the original packet, resolved candidate, independent audit
and exact existing v3 literal/number ledger. Non-dominant Chinese narration
requires an additional pinned, exact-condition main review receipt.
"""

import gzip
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from .source_field_evidence import resolve_candidate, validate_source
from .text_calibration import caption_checks

_TOKEN = object()
_RULE = "caption_checks_v3_existing_locked_literals_min10_or_exact_main_review"


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(value, message):
    _require(isinstance(value, dict), message)
    return value


def _json(data):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, "Duplicate JSON key in language evidence.")
            result[key] = value
        return result

    return json.loads(
        data,
        object_pairs_hook=unique_pairs,
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON in language evidence.")),
    )


def _path(reference, base):
    _require(isinstance(reference, str) and bool(reference.strip()), "Missing language evidence file path.")
    path = Path(reference)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


@lru_cache(maxsize=8)
def _pinned_bytes(path, expected, identity):
    data = Path(path).read_bytes()
    _require(_sha(data) == expected, "Language evidence file SHA256 mismatch.")
    return data


def _read_pinned(path, expected):
    _require(
        isinstance(expected, str) and re.fullmatch(r"[0-9a-f]{64}", expected),
        "Missing or malformed language evidence SHA256.",
    )
    try:
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return _pinned_bytes(str(path), expected, identity)
    except OSError as error:
        raise ValueError("Language evidence file is unavailable.") from error


@lru_cache(maxsize=4)
def _ledger_entries(data, compressed):
    if compressed:
        data = gzip.decompress(data)
    entries, groups = {}, set()
    for line in data.splitlines():
        if not line.strip():
            continue
        entry = _object(_json(line), "Malformed condition language ledger entry.")
        _require(
            entry.get("schema") == "qwen_image_21.source_bound_language_entry.v1",
            "Unknown condition language ledger schema.",
        )
        identity, group = entry.get("id"), entry.get("source_group")
        _require(
            isinstance(identity, str) and bool(identity) and isinstance(group, str),
            "Missing condition identity in language ledger.",
        )
        _require(
            identity not in entries and group not in groups, "Duplicate condition/source group in language ledger."
        )
        entries[identity] = _canonical(entry)
        groups.add(group)
    _require(bool(entries), "Empty condition language ledger.")
    return entries


@dataclass(frozen=True)
class SourceBoundLanguageContext:
    """Opaque verified snapshot; construct through approved_language_context."""

    _payload: bytes = field(repr=False)
    _seal: object = field(repr=False)

    def __post_init__(self):
        if self._seal is not _TOKEN:
            raise TypeError("Language contexts must come from approved_language_context.")


@dataclass(frozen=True)
class VerifiedLanguageReview:
    """Opaque report/ledger snapshot, created once at the existing approval gate."""

    _entries: object = field(repr=False)
    _manual_receipts: object = field(repr=False)
    _report_sha256: str
    _ledger_sha256: str
    _base_directory: Path = field(repr=False)
    _seal: object = field(repr=False)

    def __post_init__(self):
        if self._seal is not _TOKEN:
            raise TypeError("Language reviews must come from verified_language_review.")


def _read_manual_receipt(reference, base_directory, *, approved_designated_sha256=()):
    reference = _object(reference, "Malformed exact main narrative review reference.")
    path = _path(reference.get("path"), base_directory)
    data = _read_pinned(path, reference.get("sha256"))
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    receipt = _object(_json(data), "Malformed exact narrative review.")
    schema = receipt.get("schema")
    reviewer, actor = receipt.get("reviewer"), receipt.get("reviewer_actor_id")
    if schema == "qwen_image_21.main_exact_language_review.v1":
        _require(
            receipt.get("main_read_complete_all12_captions_and_audit_narrative_fields") is True
            and receipt.get("not_blanket_audit_or_quoted_string_waiver") is True,
            "Missing exact main narrative review provenance/scope.",
        )
    elif schema == "qwen_image_21.designated_exact_language_review.v1":
        _require(
            reference["sha256"] in approved_designated_sha256,
            "Designated receipt SHA is not approved by the parent semantic report.",
        )
        _require(
            isinstance(reviewer, str)
            and bool(reviewer.strip())
            and isinstance(actor, str)
            and bool(actor.strip())
            and receipt.get("actual_complete_caption_and_audit_review") is True
            and receipt.get("corpus_approved") is False
            and receipt.get("training_approved") is False,
            "Missing designated reviewer/read/scope provenance.",
        )
    else:
        raise ValueError("Unknown exact narrative review schema.")
    cases = receipt.get("cases")
    _require(isinstance(cases, list), "Exact main narrative review has no case list.")
    indexed = {}
    for case in cases:
        _require(
            isinstance(case, dict) and isinstance(case.get("id"), str) and case["id"] not in indexed,
            "Malformed/duplicate exact narrative review case.",
        )
        indexed[case["id"]] = _canonical(
            {
                **case,
                "_verified_review_schema": schema,
                "_verified_reviewer": reviewer,
                "_verified_reviewer_actor_id": actor,
            }
        )
    return (str(path), reference["sha256"]), MappingProxyType(indexed)


def verified_language_review(report_bytes, *, report_sha256, base_directory):
    """Called ONLY with the bytes/base already verified by validate_training_approval.

    Main's integration must overwrite ``_source_bound_language_review`` in the
    returned approval dictionary, including setting it to None for old reports.
    Any same-named JSON input is therefore never a trusted context.
    """
    _require(
        isinstance(report_bytes, bytes) and _sha(report_bytes) == report_sha256,
        "Verified semantic report bytes/hash differ.",
    )
    report = _object(_json(report_bytes), "Malformed verified semantic report.")
    policy = report.get("source_bound_language")
    if policy is None:
        return None
    policy = _object(policy, "Malformed verified language ledger policy.")
    _require(
        policy.get("schema") == "qwen_image_21.source_bound_language_policy.v1" and policy.get("rule") == _RULE,
        "Unapproved source-bound language policy.",
    )
    reference = _object(policy.get("ledger"), "Semantic report has no condition ledger binding.")
    base = Path(base_directory).resolve()
    ledger_path = _path(reference.get("path"), base)
    entries = _ledger_entries(_read_pinned(ledger_path, reference.get("sha256")), ledger_path.suffix == ".gz")
    approved_designated = policy.get("approved_designated_review_sha256", [])
    _require(
        isinstance(approved_designated, list)
        and all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in approved_designated),
        "Malformed parent-approved designated receipt SHA list.",
    )
    manual = {}
    for data in entries.values():
        entry = _json(data)
        if entry.get("narrative_review") is not None:
            reference = _object(entry["narrative_review"], "Malformed narrative review reference.")
            key = (str(_path(reference.get("path"), base)), reference.get("sha256"))
            if key not in manual:
                actual_key, indexed = _read_manual_receipt(
                    reference, base, approved_designated_sha256=frozenset(approved_designated)
                )
                manual[actual_key] = indexed
    return VerifiedLanguageReview(
        MappingProxyType(dict(entries)),
        MappingProxyType(manual),
        report_sha256,
        policy["ledger"]["sha256"],
        base,
        _TOKEN,
    )


def _binding(entry):
    packet = entry["source_packet"]
    candidate, audit = entry["candidate"], entry["independent_audit"]
    return {
        "schema": "qwen_image_21.source_bound_language_evidence.v1",
        "id": packet["id"],
        "source_group": packet["source_group"],
        "prompt_sha256": _sha(candidate["prompt"].encode()),
        "source_packet_sha256": _sha(_canonical(packet)),
        "candidate_sha256": _sha(_canonical(candidate)),
        "audit_sha256": _sha(_canonical(audit)),
    }


def _verify_source_and_audit(row, entry, reply=None):
    packet = _object(entry.get("source_packet"), "Missing immutable source packet.")
    candidate = _object(entry.get("candidate"), "Missing exact resolved candidate.")
    audit = _object(entry.get("independent_audit"), "Missing independent source audit.")
    _require(
        packet.get("language") == row.get("language") == "zh"
        and row.get("task") == "t2i"
        and packet.get("split") == row.get("split") == "train",
        "Language evidence is only for source-bound train T2I Chinese.",
    )
    _require(
        row.get("pe_status") == "structured_reply_validated",
        "Unvalidated PE cannot use source-bound language evidence.",
    )
    provenance = _object(row.get("pe_provenance"), "Missing economy producer provenance.")
    _require(
        provenance.get("backend") == "economy"
        and provenance.get("actual_model") == "gpt-6-luna"
        and provenance.get("native_pe_parity") is False,
        "Source-bound language evidence cannot relax native/unreviewed producers.",
    )
    _require(packet.get("producer") == "ECONOMY_TEXT_PE", "Wrong immutable source producer.")
    _require(
        packet.get("subtype") in {"ordinary", "transparent"} and packet["subtype"] == row.get("subtype"),
        "Source-bound subtype changed.",
    )
    _require(
        packet.get("id") == row.get("id") == entry.get("id")
        and packet.get("source_group") == row.get("source_group") == entry.get("source_group"),
        "Source-bound row identity changed.",
    )
    validate_source(packet)
    _require(
        packet.get("original_prompt") == packet["source_fields"]["prompt"]
        and _sha(packet["original_prompt"].strip().encode()) == packet["source_group"],
        "Original source prompt/group identity changed.",
    )
    for key in ("source_fields", "source_field_sha256", "full_five_field_source_sha256"):
        if key in row:
            _require(row[key] == packet[key], "Manifest original source fields changed.")
    groups = defaultdict(list)
    for item in candidate.get("fact_bindings", ()):
        _require(isinstance(item, dict) and type(item.get("reference_group")) is int, "Missing resolved binding group.")
        groups[item["reference_group"]].append(item)
    _require(list(groups) == list(range(len(groups))), "Malformed resolved binding groups.")
    wire = {key: value for key, value in candidate.items() if key != "fact_bindings"}
    wire["fact_bindings"] = []
    for values in groups.values():
        _require(
            all(item.get("caption_fact") == values[0].get("caption_fact") for item in values),
            "Inconsistent caption facts within binding group.",
        )
        wire["fact_bindings"].append(
            {
                "caption_fact": values[0]["caption_fact"],
                "source_field_ids": [item.get("source_field_reference") for item in values],
            }
        )
    resolved, _ = resolve_candidate(packet, wire)
    _require(resolved == candidate, "Resolved source bindings differ from immutable candidate.")
    _require(
        isinstance(candidate.get("prompt"), str)
        and bool(candidate["prompt"].strip())
        and candidate["prompt"] == row.get("prompt"),
        "Manifest prompt differs from hash-bound candidate.",
    )
    ratio = candidate.get("wh_ratio")
    _require(
        isinstance(ratio, str) and re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", ratio) and ratio == packet.get("wh_ratio"),
        "Malformed or changed source-bound framing.",
    )
    native_reply = _object(row.get("pe_native_reply"), "Missing source-bound native reply.")
    _require(
        native_reply.get("rewritten_prompt") == candidate["prompt"]
        and native_reply.get("wh_ratio") == ratio
        and not native_reply.get("ratio_follow"),
        "Manifest native reply differs from source-bound candidate.",
    )
    if "native_framing" in row:
        _require(row["native_framing"] == {"wh_ratio": ratio}, "Manifest framing changed.")
    if reply is not None:
        _require(
            isinstance(reply, dict) and reply == native_reply,
            "Public reply differs from the verified language context.",
        )
    _require(
        audit.get("verdict") == "pass" and audit.get("missing_archival_facts") is False,
        "Independent source audit did not pass.",
    )
    for key in ("factual_preservation", "literals_preserved", "framing_preserved", "reference_entailment"):
        _require(audit.get(key) is True, "Independent source audit failed: " + key)
    if packet["subtype"] == "transparent":
        _require(audit.get("alpha_background_correct") is True, "Independent alpha background audit failed.")
    checks = caption_checks(packet, candidate, audit, checker_version="v3")
    _require(checks["decision"] == "pass", "Existing v3 source-bound caption gates failed.")
    counts = checks["actual_narrative_counts"]
    _require(
        counts["chinese"] >= 10 and checks["chinese_narration_audit_used"] is True,
        "At least ten actual post-literal Chinese characters and Chinese audit are required.",
    )
    label_ledger = _object(entry.get("label_ledger"), "Missing existing literal/number ledger.")
    _require(
        label_ledger
        == {
            "policy": "existing_locked_literals_v3",
            "effective_locked_literals": checks["effective_locked_literals"],
            "effective_locked_numbers": checks["effective_locked_numbers"],
            "source_field_sha256": packet["source_field_sha256"],
        },
        "Literal/number/source-label ledger differs from unchanged v3 checks.",
    )
    _require(
        row.get("source_bound_language_evidence") == _binding(entry),
        "Manifest condition/source/candidate/audit hash binding changed.",
    )
    return checks


def _manual_review(entry, review):
    reference = _object(entry.get("narrative_review"), "Exact main narrative review is required.")
    path = _path(reference.get("path"), review._base_directory)
    indexed = review._manual_receipts.get((str(path), reference.get("sha256")))
    _require(indexed is not None, "Main narrative receipt was not in the verified report ledger.")
    binding = _binding(entry)
    data = indexed.get(binding["id"])
    _require(data is not None, "Condition was not reviewed in the exact main receipt.")
    case = _json(data)
    expected = {
        key: binding[key]
        for key in ("id", "source_group", "prompt_sha256", "candidate_sha256", "audit_sha256", "source_packet_sha256")
    }
    expected.update(
        source_five_field_sha256=entry["source_packet"]["full_five_field_source_sha256"],
        actual_narrative_language="zh",
        narrative_semantic_review="PASS_EXACT_CONDITION_ONLY",
    )
    _require(
        all(case.get(key) == value for key, value in expected.items()),
        "Exact main narrative review tuple differs from this condition.",
    )
    if case["_verified_review_schema"] == "qwen_image_21.main_exact_language_review.v1":
        _require(case.get("main_actual_complete_caption_review") is True, "Exact main review was not actually read.")
    else:
        _require(
            case.get("reviewed_by") == case["_verified_reviewer"]
            and case.get("actual_complete_caption_review") is True
            and case.get("actual_complete_audit_review") is True
            and isinstance(case.get("semantic_reason"), str)
            and bool(case["semantic_reason"].strip()),
            "Missing designated case read/reviewer/reason provenance.",
        )
    _require(
        case.get("all_source_entailment_numeric_literal_ratio_and_alpha_gates_still_required") is True,
        "Exact review cannot waive the other source/audit gates.",
    )
    return {"path": str(path), "sha256": reference["sha256"], "schema": case["_verified_review_schema"]}


def approved_language_context(row, approval):
    """Authenticate language-only evidence; the independent training gate stays mandatory."""
    if not isinstance(row, dict):
        raise TypeError("Malformed source-bound manifest row.")
    if row.get("source_bound_language_evidence") is None:
        return None
    evidence = _object(row["source_bound_language_evidence"], "Malformed row language evidence.")
    _require(
        evidence.get("schema") == "qwen_image_21.source_bound_language_evidence.v1",
        "Unknown row language evidence schema.",
    )
    approval = _object(approval, "Missing hash-bound semantic approval.")
    _require(
        approval.get("schema") == "qwen_image_21.training_approval.v1"
        and approval.get("purpose") == "local_noncommercial_research",
        "Unknown semantic approval scope.",
    )
    review = _object(approval.get("semantic_review"), "Missing semantic review binding.")
    _require(
        review.get("approved") is True
        and isinstance(review.get("reviewer"), str)
        and bool(review["reviewer"].strip())
        and isinstance(review.get("reviewed_at"), str)
        and bool(review["reviewed_at"].strip()),
        "Semantic review provenance is not approved.",
    )
    verified = approval.get("_source_bound_language_review")
    _require(
        type(verified) is VerifiedLanguageReview
        and verified._seal is _TOKEN
        and verified._report_sha256 == review.get("report_sha256"),
        "Missing typed report context from the actual validate_training_approval gate.",
    )
    entry_bytes = verified._entries.get(row.get("id"))
    _require(entry_bytes is not None, "Condition is absent from the approved language ledger.")
    entry = _json(entry_bytes)
    checks = _verify_source_and_audit(row, entry)
    counts = checks["actual_narrative_counts"]
    manual = None
    if entry.get("narrative_review") is not None:
        manual = _manual_review(entry, verified)
    if counts["chinese"] < counts["latin"]:
        _require(manual is not None, "Residual Latin-dominant condition requires exact main review.")
    payload = {
        "entry": entry,
        "manual_review": manual,
        "report_sha256": verified._report_sha256,
        "ledger_sha256": verified._ledger_sha256,
    }
    return SourceBoundLanguageContext(_canonical(payload), _TOKEN)


def validate_source_bound_chinese(seed, reply, *, source_bound_language):
    """Validate an exact reply using an opaque authenticated language context."""
    _require(
        type(source_bound_language) is SourceBoundLanguageContext and source_bound_language._seal is _TOKEN,
        "Source-bound Chinese admission requires a typed verified context.",
    )
    payload = _json(source_bound_language._payload)
    entry = payload["entry"]
    checks = _verify_source_and_audit(seed, entry, reply)
    counts = checks["actual_narrative_counts"]
    _require(
        counts["chinese"] >= counts["latin"] or payload["manual_review"] is not None,
        "No exact main review for residual Latin-dominant narration.",
    )
