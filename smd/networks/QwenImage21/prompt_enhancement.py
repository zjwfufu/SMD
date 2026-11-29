# SPDX-License-Identifier: Apache-2.0
"""Pinned official PE provenance; no model loading, API calls, or prompt copying."""

import json
import re

PE_PROFILES = {
    "t2i": {
        "model": "Qwen/Qwen-Image-2.1-PE-T2I",
        "revision": "f3ed7985c788ad75b3ab7223e0c4c51e2a43545b",
        "system_prompt_sha256": "a77c9a06c59b120741141d9514b95682bb8761d02bec49ca61def7b2b3d9fb99",
    },
    "edit": {
        "model": "Qwen/Qwen-Image-2.1-PE-I2I",
        "revision": "72927bc08afc99b7888ceb7d7d51a12db3700bbd",
        "system_prompt_sha256": "e378fea686a1431581ba4c654d332ae96adad633f144ae738ec8ce9c4fd66439",
    },
}


def validate_pe_provenance(task, provenance):
    profile = PE_PROFILES[task]
    backend = provenance.get("backend")
    if backend not in {"native", "economy"} or not provenance.get("actual_model"):
        raise ValueError("PE reply must identify its actual native/economy producer.")
    if backend == "native":
        if (
            provenance["actual_model"] != profile["model"]
            or provenance.get("actual_model_revision") != profile["revision"]
            or provenance.get("system_prompt_sha256") != profile["system_prompt_sha256"]
        ):
            raise ValueError("Native PE provenance does not match the pinned model and system prompt.")
    elif provenance.get("native_pe_parity") is True:
        raise ValueError("Economy PE cannot claim native PE parity.")
    return provenance


def validate_reply_structure(seed, reply, *, source_bound_language=None):
    if seed.get("language") not in {"en", "zh"}:
        raise ValueError("Qwen21 bilingual PE records require explicit en/zh language.")
    data = json.loads(reply) if isinstance(reply, str) else reply
    prompt = data.get("rewritten_prompt", "").strip()
    if not prompt:
        raise ValueError("Native PE reply lacks rewritten_prompt.")
    if seed["language"] == "zh":
        chinese = sum("\u3400" <= char <= "\u9fff" for char in prompt)
        latin = sum(character.isascii() and character.isalpha() for character in prompt)
        if not chinese or chinese < latin:
            if source_bound_language is None:
                raise ValueError("Chinese PE request did not produce predominantly Chinese text.")
            from .source_bound_admission import validate_source_bound_chinese

            validate_source_bound_chinese(
                seed, data, source_bound_language=source_bound_language
            )
    if seed.get("subtype") == "transparent" and not any(
        marker in prompt.lower() for marker in ("alpha", "rgba", "transparent", "transparency", "透明")
    ):
        raise ValueError("Transparent PE reply lost native alpha/transparency intent.")
    ratio, follow = data.get("wh_ratio", ""), data.get("ratio_follow", "")
    if ratio:
        parts = ratio.split(":")
        if len(parts) != 2 or not all(part.isdigit() and int(part) > 0 for part in parts):
            raise ValueError("Malformed native wh_ratio.")
    if seed["task"] == "edit" and not ratio and not follow:
        raise ValueError("Editing PE requires wh_ratio or ratio_follow.")
    if follow:
        match = re.fullmatch(r"<image([1-9][0-9]*)>", follow)
        if not match or int(match[1]) > seed.get("source_image_count", 1):
            raise ValueError("Native PE ratio_follow refers to an absent source image.")
    return data
