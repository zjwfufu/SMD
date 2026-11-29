# SPDX-License-Identifier: Apache-2.0
"""Check training data, weights and previews before distributed/model initialization."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from shlex import join

ROOT = Path(__file__).resolve().parents[2]


def resource_hint(config_path, *, model=None, config=None):
    path = Path(config_path).resolve()
    if model is None and path.parent == ROOT / "smd/configs/experiments" and path.suffix == ".py":
        model = path.stem
    if model is None and config is not None:
        from smd.callbacks.sampling.inputs.cache import cache_key

        try:
            model = cache_key(config)
        except (AttributeError, ValueError):
            pass
    if model is None:
        return "Download the matching experiment's resources with python tools/download_resources.py --model EXPERIMENT."
    if model == "moss_image":
        return (
            "Build MOSS fixed conditions locally with:\n"
            "  python tools/cache_moss_prompt_samples.py\n"
            "For changed preprocessing, rebuild with --force. MOSS's encoded cache is not hosted."
        )
    command = join(["python", "tools/download_resources.py", "--model", model])
    return f"Restore the bundled resources with:\n  {command}\nOr add --download-resources before the standalone '-' in the training command (custom configs also need --resource-model EXPERIMENT)."


def import_training_config(config_path, *, model=None):
    from smd.configs.config_utils import import_config_from_python_file

    try:
        return import_config_from_python_file(config_path)
    except FileNotFoundError as error:
        # Signature construction reads source manifests before CLI overrides.
        # Leave unrelated configuration/data errors unchanged.
        if not error.filename or not Path(error.filename).resolve().is_relative_to(ROOT / "assets"):
            raise
        raise FileNotFoundError(
            f"Training configuration needs a missing asset: {error.filename}\n"
            + resource_hint(config_path, model=model)
        ) from error


def validate_training_weights(config, *, config_path, model=None):
    """Check configured extra weights without requiring bundled paths or values."""
    target = str(getattr(config.model, "net", {}).get("_target_", ""))
    if ".QwenImage21." in target:
        from smd.datasets.qwen_image_21 import preflight_joint_manifests

        loader = config.dataloader_train
        preflight_joint_manifests(loader.t2i_manifest, loader.edit_manifest, loader.approval_manifest)
        return
    if ".MOSSImage." in str(getattr(config.model, "net", {}).get("_target_", "")):
        validate_moss_training_data(config)
    if ".causal." not in str(config.model_class.get("_target_", "")):
        return
    keys = ["student_init_checkpoint"]
    if config.model.causal_teacher_type == "causal":
        keys.append("causal_teacher_checkpoint")
    missing = []
    for key in keys:
        value = getattr(config.model, key, "")
        if not value:
            if key == "causal_teacher_checkpoint":
                missing.append(f"model.{key}: no checkpoint configured")
            continue
        if not Path(value).is_file() or Path(value).stat().st_size == 0:
            missing.append(f"model.{key}: {value}")
    if missing:
        raise FileNotFoundError(
            "Missing causal training checkpoints (checked before model initialization):\n  "
            + "\n  ".join(missing) + "\n"
            + resource_hint(config_path, model=model, config=config)
            + "\nThe bundled weights install under SMD_MODEL_ROOT/causal_forcing "
            "(default: models/causal_forcing). For custom checkpoint paths, prepare those exact files."
        )


def validate_moss_training_data(config):
    """Reject raw, format-only or unreviewed MOSS corpora before model loading."""
    import pyarrow.parquet as pq

    loader = config.dataloader_train
    if str(loader.get("_target_", "")).endswith(".MOSSImagePromptLoader"):
        from smd.datasets.moss_image import validate_training_manifest

        validate_training_manifest(loader.dataset_path, loader.metadata_path, loader.approval_manifest)
        return
    path = Path(loader.dataset_path)
    train = path.parent if path.suffix == ".parquet" else path
    if train.name != "train":
        raise ValueError("MOSS training data must use the reviewed dataset's train/ split, not validation/test or raw source.")
    root = train.parent
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing MOSS enhanced-dataset manifest: {manifest_path}. "
            "Raw/dense prompts and formatting-only cleanup are not approved distillation data."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError("MOSS enhanced-dataset manifest must be an object.")
    if manifest.get("semantic_enhancement") is not True or manifest.get("training_ready") is not True:
        raise ValueError("MOSS dataset is not approved after semantic enhancement and quality review.")
    if loader.get("prompt_key") != "moss_prompt" or manifest.get("prompt_key") != "moss_prompt":
        raise ValueError("MOSS training must read the reviewed moss_prompt column, not source variants.")
    review = manifest.get("quality_review", {})
    content = manifest.get("content_sha256", "")
    if (
        not isinstance(review, dict)
        or review.get("status") != "approved" or not isinstance(content, str) or len(content) != 64
        or review.get("content_sha256") != content or review.get("critical_errors") != 0
        or type(review.get("critical_errors")) is not int
        or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip()
    ):
        raise ValueError("MOSS quality review must be explicit and bound to this dataset content fingerprint.")
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        raise ValueError("MOSS manifest must bind the exported Parquet files and their hashes.")
    files_sha256 = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if review.get("files_sha256") != files_sha256:
        raise ValueError("MOSS quality review no longer matches the exported shard catalog.")
    selected = [path] if path.is_file() else sorted(train.glob(loader.get("file_glob", "*")))
    selected = [p for p in selected if p.is_file()]
    if not selected or any(p.suffix != ".parquet" for p in selected):
        raise ValueError("MOSS loader must select nonempty, manifest-listed Parquet training shards only.")
    train_files = {}
    for name, info in files.items():
        relative = Path(name)
        if relative.parts[:1] != ("train",):
            continue
        shard = (root / relative).resolve()
        if not shard.is_relative_to(train.resolve()) or not shard.is_file():
            raise ValueError(f"MOSS manifest names an invalid training shard: {name}")
        train_files[shard] = info
    if not {p.resolve() for p in selected} <= train_files.keys():
        raise ValueError("MOSS loader selects files not covered by the enhanced-dataset manifest.")
    source_rows = set()
    categories = Counter()
    for shard, info in train_files.items():
        digest = hashlib.sha256()
        with shard.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != info["sha256"]:
            raise ValueError(f"MOSS training shard checksum mismatch: {shard}")
        table = pq.ParquetFile(shard)
        if table.metadata.num_rows != info["rows"] or info["rows"] <= 0:
            raise ValueError(f"MOSS training shard row count mismatch: {shard}")
        for batch in table.iter_batches(columns=["source_row", "moss_prompt"]):
            values = batch.to_pydict()
            for source_row, prompt in zip(values["source_row"], values["moss_prompt"]):
                if not isinstance(source_row, str) or not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"Invalid MOSS source binding or prompt in {shard}")
                if source_row in source_rows:
                    raise ValueError(f"Duplicate enhanced MOSS source row: {source_row}")
                source_rows.add(source_row)
                categories[source_row.split(":")[0]] += 1
    reviewed = review.get("reviewed_source_rows", [])
    if (
        not isinstance(reviewed, list) or any(not isinstance(row, str) for row in reviewed)
        or len(set(reviewed)) != len(reviewed) or not set(reviewed) <= source_rows
        or len(reviewed) < min(100, len(source_rows))
    ):
        raise ValueError("MOSS quality review needs a unique, source-bound sample of at least 100 training rows (or all smaller data).")
    reviewed_categories = Counter(row.split(":")[0] for row in reviewed)
    if any(reviewed_categories[category] < min(20, count) for category, count in categories.items()):
        raise ValueError("MOSS quality review must cover at least 20 training rows per category (or all smaller categories).")


def validate_preview_resources(config, *, config_path, model=None):
    from smd.callbacks.sampling.inputs.cache import read_cache
    from smd.callbacks.sampling.samplers import BatchSampleCallback, PromptSampleCallback
    from smd.configs.config_validation import _resolve_target

    callbacks = getattr(getattr(config, "trainer", None), "callbacks", {})
    items = callbacks.items() if hasattr(callbacks, "items") else enumerate(callbacks)
    needs_lighting = False
    for name, node in items:
        target = _resolve_target(node.get("_target_"))
        if not isinstance(target, type) or not issubclass(target, (BatchSampleCallback, PromptSampleCallback)):
            continue
        if node.get("every_n", 500) <= 0:
            continue
        needs_lighting = True
        if not issubclass(target, PromptSampleCallback):
            continue
        path = node.get("cache")
        if not path:
            raise ValueError(f"trainer.callbacks.{name}.cache must name a prepared fixed preview manifest.")
        try:
            # Use the normal reader: signature, payload hashes, CPU decoding and
            # condition validation must agree with the actual callback.
            read_cache(path, expected_signature=node.get("cache_signature"))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            hint = resource_hint(config_path, model=model, config=config)
            builder = (
                "tools/cache_moss_prompt_samples.py"
                if ".MOSSImage." in str(config.model.net.get("_target_", ""))
                else "tools/cache_prompt_samples.py"
            )
            raise RuntimeError(
                f"Fixed preview preflight failed for trainer.callbacks.{name} ({path}): {error}\n"
                f"{hint}\nFor a custom cache, restore its files or rebuild it with "
                f"python {builder}. For changed inputs/preprocessing, "
                "use --force when rebuilding; do not bypass the signature or hash checks."
            ) from error

    net = config.model.net
    if needs_lighting and ".Trellis2." in str(net.get("_target_", "")) and "tex" in net.get("ckpt_name", ""):
        lighting = ROOT / "assets/hdri/forest.exr"
        if not lighting.is_file():
            raise FileNotFoundError(
                f"Texture previews require {lighting}. Restore it from Git or run python assets/hdri/generate.py."
            )
