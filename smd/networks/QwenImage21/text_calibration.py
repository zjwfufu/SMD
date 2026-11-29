# SPDX-License-Identifier: Apache-2.0
"""Conservative text-pilot checks, never semantic approval or moderation."""

import hashlib
import re


def numeric_token_present(prompt, number):
    """Match exact numeric text,not a decimal/year substring or Chinese word boundary."""
    pattern = (
        r"(?<!\d)(?<!\d\.)(?<!\d,)" + re.escape(number)
        + r"(?!\d)(?![.,]\d)(?![eE][+-]?\d)"
    )
    return re.search(pattern, prompt) is not None


def source_numeric_tokens(prompt):
    """Extract maximal source numbers without truncating a comma value before punctuation."""
    pattern = (
        r"(?<!\d)(?<!\d\.)(?<!\d,)[+±−-]?\d+(?:[.,]\d+)*(?:[eE][+-]?\d+)?(?:%|°)?"
        r"(?!\d)(?![.,]\d)(?![eE][+-]?\d)"
    )
    return list(dict.fromkeys(match[0] for match in re.finditer(pattern, prompt)))


def resolved_source_numbers(packet):
    maximal = source_numeric_tokens(packet["source_fields"]["prompt"])
    resolved = []
    for number in packet.get("locked_numbers", ()):
        replacements = [number]
        if number not in maximal:
            complete = [value for value in maximal if value.startswith(number + ",")]
            if complete:
                replacements = complete
        for value in replacements:
            if value not in resolved:
                resolved.append(value)
    return resolved


def resolved_source_literals(packet):
    """Resolve prose artifacts only against explicit original title/legend evidence."""
    original = packet["source_fields"]["prompt"]
    evidence = []
    for match in re.finditer(r'\btitled\s+\*\*["“]([^"”\n]+)["”]\*\*', original, re.I):
        evidence.append((match[1], match[0]))
    for match in re.finditer(
        r'(?im)^\s*[-*]?\s*\*\*(?:main\s+)?title(?:\s*\([^)]*\))?:\*\*\s*["“]([^"”\n]+)["”]',
        original,
    ):
        evidence.append((match[1], match[0]))
    for match in re.finditer(
        r'(?im)^\s*#{1,6}\s+\*\*([^*\n]+?)\s+\([^()\n]*\b(?:bar|line|marker|series)\)\*\*',
        original,
    ):
        evidence.append((match[1].strip(), match[0]))
    explicit = {text for text, _ in evidence}
    literals, resolutions = [], []
    for literal in packet.get("locked_literals", ()):
        replacement = literal
        if literal not in explicit:
            for visible, quote in evidence:
                if literal in (visible + ".", visible + ","):
                    replacement = visible
                    resolutions.append(dict(
                        original=literal, visible_string=visible,
                        source_field="prompt", explicit_source_quote=quote,
                    ))
                    break
        if replacement not in literals:
            literals.append(replacement)
    return literals, resolutions


def caption_checks(packet, candidate, audit, *, checker_version="v1"):
    if checker_version not in {"v1", "v2", "v3"}:
        raise ValueError("Unknown text checker version.")
    modern = checker_version in {"v2", "v3"}
    prompt = candidate.get("prompt", "")
    issues, review = [], []
    if not isinstance(prompt, str) or not prompt.strip():
        issues.append("empty_caption")
        prompt = ""
    if candidate.get("wh_ratio") != packet["wh_ratio"]:
        issues.append("locked_ratio_changed")
    narrative = prompt
    literals = packet.get("locked_literals", ())
    resolutions = []
    if modern:
        literals, resolutions = resolved_source_literals(packet)
    for literal in literals:
        if literal not in prompt:
            issues.append("missing_literal:" + literal)
        narrative = narrative.replace(literal, "")
    numbers = packet.get("locked_numbers", ())
    if checker_version == "v3":
        numbers = resolved_source_numbers(packet)
    elif modern:
        numbers = dict.fromkeys(numbers)
    for number in numbers:
        present = numeric_token_present(prompt, number) if modern else re.search(
            r"(?<![\w.])" + re.escape(number) + r"(?![\w.])", prompt
        )
        if not present:
            issues.append("missing_number:" + number)
    chinese = sum("\u3400" <= char <= "\u9fff" for char in narrative)
    latin = sum(char.isascii() and char.isalpha() for char in narrative)
    chinese_audit = str(audit.get("actual_narrative_language", "")).lower().startswith(("中文", "chinese", "zh"))
    chinese_narration = chinese >= 10 and chinese_audit
    if packet["language"] == "zh" and (
        not chinese or (chinese < latin and not (modern and chinese_narration))
    ):
        issues.append("narrative_not_predominantly_chinese")
    if packet["language"] == "en" and (not latin or chinese > max(3, latin // 10)):
        issues.append("narrative_not_predominantly_english")
    if packet["subtype"] == "transparent":
        alpha = re.search(r"rgba|alpha|阿尔法|α\s*通道", prompt, re.I)
        background = re.search(
            r"transparent\s+background|background\s+(?:is\s+)?(?:fully\s+)?transparent"
            r"|透明(?:的)?背景|背景.{0,8}透明", prompt, re.I,
        )
        if not alpha or not background:
            issues.append("missing_explicit_alpha_and_transparent_background")
    bindings = candidate.get("fact_bindings", [])
    if not bindings:
        issues.append("missing_source_fact_bindings")
    for binding in bindings:
        quote, field = binding.get("source_quote", ""), binding.get("source_field", "")
        if not quote or quote not in packet["source_fields"].get(field, ""):
            issues.append("unsupported_source_quote")
    if modern:
        source = "\n".join(packet["source_fields"].values())
        for match in re.finditer(r'\d+(?:\.\d+)?"', source):
            escaped = match[0].replace('"', '\\"')
            if escaped in prompt:
                issues.append("introduced_literal_backslash:" + match[0])
        if re.search(
            r"\boriginal (?:prompt|source) (?:gives|provides|states|says)"
            r"|\b(?:the )?source (?:text|description|material) (?:gives|provides|states)"
            r"|\bno wording is specified\b|\bdirection (?:is )?not specified\b"
            r"|原文(?:给出|提供|指出)|资料(?:列出|给出|提供)",
            prompt, re.I,
        ):
            issues.append("nonvisual_meta_commentary")
        if checker_version == "v3" and packet.get("preserve_caption_sha256"):
            if hashlib.sha256(prompt.encode()).hexdigest() != packet["preserve_caption_sha256"]:
                issues.append("previously_correct_caption_bytes_changed")
    if candidate.get("requires_source_review") or candidate.get("missing_facts"):
        review.append("generator_requires_source_fact_review")
    if audit.get("missing_archival_facts"):
        review.append("audit_missing_archival_measurements")
    for key in ("factual_preservation", "literals_preserved", "framing_preserved"):
        if audit.get(key) is not True:
            issues.append("audit_failed:" + key)
    if packet["subtype"] == "transparent" and audit.get("alpha_background_correct") is not True:
        issues.append("audit_failed:alpha_background_correct")
    verdict = audit.get("verdict")
    if verdict not in {"pass", "revise", "review"}:
        issues.append("invalid_independent_audit")
    if verdict == "review":
        review.extend(audit.get("issues") or ["audit_requires_review"])
    elif verdict == "revise":
        issues.extend(audit.get("issues") or ["audit_requires_revision"])
    decision = "review" if review else "revise" if issues else "pass"
    result = dict(
        decision=decision, deterministic_issues=issues, source_review_reasons=review,
        actual_narrative_counts=dict(chinese=chinese, latin=latin),
        native_pe_parity=False, corpus_approved=False, training_ready=False,
    )
    if modern:
        result.update(checker_version="qwen21-text-checks-" + checker_version,
                      effective_locked_literals=list(literals),
                      literal_resolution_evidence=resolutions,
                      chinese_narration_audit_used=bool(chinese_narration))
        if checker_version == "v3":
            result.update(effective_locked_numbers=list(numbers),
                          original_extracted_numbers=list(packet.get("locked_numbers", ())))
    return result
