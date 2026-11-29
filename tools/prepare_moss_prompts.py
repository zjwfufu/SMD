# SPDX-License-Identifier: Apache-2.0
"""Stage source captions for subsequent semantic MOSS-Image enhancement.

Retain all original variants and labels. Remove assistant/Markdown presentation,
not depicted wording. This is NOT an enhancer and does NOT produce approved
distillation prompts; the output column is deliberately named source_caption.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

CATEGORIES = ("nature", "objects", "portrait", "reasoning", "text")
QUOTES = re.compile(
    r'"(?:\\.|[^"\\])*"'
    r"|(?:(?<!\S)|(?<=[\[({=:])|(?<=\s\*)|(?<=\s\*\*)|(?<=^\*)|(?<=^\*\*))"
    r"'(?:\\.|[^'\\]|(?<=\w)'(?=\w))*'(?!\w)"
    r"|“[^”]*”|‘(?:[^’]|(?<=\w)’(?=\w))*’(?!\w)"
)
INTRO = re.compile(
    r"\A\s*(?:Certainly[!.]?\s*)?(?:Here is|Here's|Below is)\b[^\n]*"
    r"(?:description|analysis|breakdown|caption)[^\n]*(?:\n|$)",
    re.IGNORECASE,
)


def adapt_caption(caption):
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("Dense captions must be nonempty strings.")
    # Preserve quoted visible wording verbatim, even if it contains Markdown.
    quoted = []

    def protect(match):
        quoted.append(match.group(0))
        return f"\x00{len(quoted) - 1}\x00"

    protected = QUOTES.sub(protect, caption)
    protected = INTRO.sub(
        lambda match: " ".join(re.findall(r"\x00\d+\x00", match.group(0))) + "\n",
        protected, count=1,
    )
    lines = []
    for raw in protected.splitlines():
        line = raw.strip()
        if re.fullmatch(r"[-*_]{3,}", line):
            continue
        heading = bool(re.match(r"^#{1,6}\s", line))
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^[-*]\s+", "", line)
        line = line.replace("**", "").replace("__", "")
        if heading and line and not line.endswith((".", ":", "!", "?")):
            line += ":"
        if line:
            lines.append(line)
    result = "\n".join(lines).strip()
    for index, original in enumerate(quoted):
        result = result.replace(f"\x00{index}\x00", original)
    if not result:
        raise ValueError("Caption adaptation produced an empty description.")
    cursor = 0
    for original in quoted:
        position = result.find(original, cursor)
        if position < 0:
            raise ValueError("Caption adaptation changed quoted wording.")
        cursor = position + len(original)
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(input_root, output_root, tokenizer, validation_modulus=150):
    if validation_modulus < 2:
        raise ValueError("validation_modulus must be at least two.")
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite {output_root}.")
    files = [input_root / f"{category}.parquet" for category in CATEGORIES]
    records = []
    for category, path in zip(CATEGORIES, files):
        rows = pq.read_table(path).to_pylist()
        if len(rows) != 30_000:
            raise ValueError(f"{path} must contain exactly 30,000 rows.")
        for index, row in enumerate(rows):
            for key in ("prompt", "mid_prompt", "dense_prompt", "category", "subcategory"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Invalid {key} at {path.name}:{index}.")
            if row["category"] != category:
                raise ValueError(f"Category mismatch at {path.name}:{index}.")
            caption = adapt_caption(row["dense_prompt"])
            # Variants and repeated short descriptions of a scene cannot leak
            # across the training/validation boundary, including categories.
            scene = hashlib.sha256(" ".join(row["prompt"].split()).encode()).hexdigest()
            split = "validation" if int(scene, 16) % validation_modulus == 0 else "train"
            records.append({
                **row, "source_caption": caption, "scene_id": scene,
                "source_row": f"{category}:{index:05d}", "split": split,
                "source_caption_sha256": hashlib.sha256(caption.encode()).hexdigest(),
            })
    lengths = []
    for start in range(0, len(records), 256):
        batch = records[start:start + 256]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": row["source_caption"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            for row in batch
        ]
        encoded = tokenizer(texts, truncation=False, add_special_tokens=True)["input_ids"]
        for row, tokens in zip(batch, encoded):
            if len(tokens) > 4096:
                raise ValueError(f"{row['source_row']} exceeds MOSS's 4096-token budget ({len(tokens)}); rewrite explicitly.")
            row["source_token_count"] = len(tokens)
            lengths.append(len(tokens))
    train_ids = {row["scene_id"] for row in records if row["split"] == "train"}
    val_ids = {row["scene_id"] for row in records if row["split"] == "validation"}
    if train_ids & val_ids:
        raise AssertionError("Scene leakage across splits.")
    output_root.mkdir(parents=True)
    output_files = {}
    for split in ("train", "validation"):
        folder = output_root / split
        folder.mkdir()
        for category in CATEGORIES:
            selected = [r for r in records if r["split"] == split and r["category"] == category]
            path = folder / f"{category}.parquet"
            pq.write_table(pa.Table.from_pylist(selected), path, compression="zstd")
            output_files[str(path.relative_to(output_root))] = {"rows": len(selected), "sha256": digest(path)}
    manifest = {
        "schema_version": 2,
        "source": "zjwfufu/SMD-Categorized-Prompts-150K",
        "input_sha256": {p.name: digest(p) for p in files},
        "rows": len(records), "category_counts": dict(Counter(r["category"] for r in records)),
        "split_counts": dict(Counter(r["split"] for r in records)),
        "source_column": "source_caption", "source_variant": "dense_prompt",
        "semantic_enhancement": False, "training_ready": False,
        "adaptation": "Lossless quoted-text-preserving caption presentation cleanup; no LLM rewrite or invented Layout.",
        "script_sha256": digest(Path(__file__)),
        "tokenizer": str(tokenizer.name_or_path), "max_tokens": max(lengths),
        "changed_rows": sum(r["source_caption"] != r["dense_prompt"] for r in records),
        "validation_modulus": validation_modulus, "scene_overlap": 0, "files": output_files,
        "license_note": "Upstream has no dataset-wide license; do not redistribute the dataset under SMD's code license.",
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Pinned source data/ directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local pinned MOSS tokenizer/ directory")
    parser.add_argument("--validation-modulus", type=int, default=150)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    manifest = prepare(args.input, args.output, tokenizer, args.validation_modulus)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
