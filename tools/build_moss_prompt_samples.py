# SPDX-License-Identifier: Apache-2.0
"""Compile editable MOSS-specific previews without loading models or GPUs."""

import argparse
import hashlib
import json
from pathlib import Path

from tools.compile_moss_prompt import compile_prompt, reject_constant, unique_object

ASSETS = Path(__file__).resolve().parents[1] / "assets/prompt_samples"


def build(source):
    asset = json.loads(source.read_text(encoding="utf-8"),
                       object_pairs_hook=unique_object, parse_constant=reject_constant)
    width, height = asset["canvas"]["width"], asset["canvas"]["height"]
    ids, prompts = [], []
    for case in asset["cases"]:
        if not isinstance(case["id"], str) or not case["id"].strip() or case["id"] in ids:
            raise ValueError("Preview case IDs must be nonempty and unique.")
        draft = case["draft"]
        if "caption" not in draft and (draft["width"], draft["height"]) != (width, height):
            raise ValueError(f"{case['id']}: Layout canvas does not match the preview canvas.")
        ids.append(case["id"])
        prompts.append(compile_prompt(draft))
    if not ids:
        raise ValueError("MOSS previews must not be empty.")
    return {
        "license": asset["license"],
        "draft_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "canvas": asset["canvas"], "case_ids": ids, "prompts": prompts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the compiled asset is missing or stale")
    args = parser.parse_args()
    result = build(ASSETS / "moss_image.drafts.json")
    output = ASSETS / "moss_image.json"
    contents = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if not output.is_file() or output.read_text(encoding="utf-8") != contents:
            raise ValueError("Compiled MOSS previews are stale; run python -m tools.build_moss_prompt_samples.")
        print(f"Checked {len(result['prompts'])} compiled MOSS previews.")
    else:
        output.write_text(contents, encoding="utf-8")
        print(f"Wrote {len(result['prompts'])} compiled MOSS previews to {output}.")


if __name__ == "__main__":
    main()
