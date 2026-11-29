# SPDX-License-Identifier: Apache-2.0
"""Source-bound Qwen21 joint records without unpacking EditData archives.

The default iterator emits single-sample batches. Bucket samplers can collate
finite cases with matching target/source geometry and native image-slot layout.
Grounded ORIGINAL_EDIT_INSTRUCTION records reuse exact source fields rather
than fabricated PE replies; every production producer remains approval-bound.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import tarfile

from PIL import Image

from smd.networks.QwenImage21.prompt_enhancement import validate_pe_provenance, validate_reply_structure


CATEGORY_REVISION = "e64a0a8632d6c6230eb88d17718a59175d6f4a11"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_manifest_rows(path):
    """Read JSONL or losslessly encoded Parquet without changing record semantics."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        metadata = parquet.schema_arrow.metadata or {}
        json_columns = json.loads(metadata.get(b"qwen_manifest_json_columns", b"[]"))
        presence_column = metadata.get(b"qwen_manifest_presence_column", b"").decode()
        for batch in parquet.iter_batches(batch_size=1024):
            for stored in batch.to_pylist():
                present = stored.pop(presence_column) if presence_column else None
                row = {key: value for key, value in stored.items() if present is None or key in present}
                for key in json_columns:
                    if key in row and row[key] is not None:
                        row[key] = json.loads(row[key])
                yield row
        return
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def validate_training_approval(approval_manifest, manifests):
    if approval_manifest is None:
        raise ValueError("Production Qwen21 loading requires a hash-bound semantic-review/training approval manifest.")
    approval = json.loads(Path(approval_manifest).read_text(encoding="utf-8"))
    if approval.get("schema") != "qwen_image_21.training_approval.v1":
        raise ValueError("Unknown Qwen21 training approval schema.")
    if approval.get("training_approved") is not True:
        raise ValueError("Qwen21 training was not explicitly approved.")
    review = approval.get("semantic_review", {})
    if review.get("approved") is not True or not review.get("reviewer") or not review.get("reviewed_at"):
        raise ValueError("Missing explicit Qwen21 semantic review provenance.")
    if not review.get("report") or not review.get("report_sha256"):
        raise ValueError("Qwen21 semantic review must bind an actual report file and hash.")
    review_path = Path(approval_manifest).parent / review["report"]
    report_bytes = review_path.read_bytes()
    if hashlib.sha256(report_bytes).hexdigest() != review.get("report_sha256"):
        raise ValueError("Qwen21 semantic review report hash differs from approval.")
    report = json.loads(report_bytes)
    for task, path in manifests.items():
        actual_hash = file_sha256(path)
        if (
            approval.get("manifest_sha256", {}).get(task) != actual_hash
            or report.get("manifest_sha256", {}).get(task) != actual_hash
        ):
            raise ValueError(f"Approved {task} manifest hash changed.")
    if approval.get("purpose") != "local_noncommercial_research":
        raise ValueError("This Qwen21 approval gate supports local noncommercial research only.")
    from smd.networks.QwenImage21.source_bound_admission import verified_language_review

    approval["_source_bound_language_review"] = verified_language_review(
        report_bytes, report_sha256=review["report_sha256"],
        base_directory=review_path.parent,
    )
    return approval


def validate_native_pe_record(row):
    """Admit pinned official PE output without legacy economy-caption heuristics.

    Native PE prose can quote long Latin inscriptions inside Chinese edit
    instructions. Language counts and historical alpha labels are observations,
    not evidence that a hash-bound native reply was produced by another model.
    """
    import re

    task = row.get("task")
    if task not in {"t2i", "edit"} or row.get("pe_status") != "official_native_completed":
        raise ValueError("Native PE records require a completed official producer.")
    producer = row.get("conditioning_producer", {})
    if producer.get("kind") != "NATIVE_PE" or producer.get("backend") != "native":
        raise ValueError("Missing explicit native PE producer.")
    validate_pe_provenance(task, producer)
    reply = row.get("pe_native_reply")
    if (
        not isinstance(row.get("prompt"), str) or not row["prompt"].strip()
        or not isinstance(reply, dict) or reply.get("rewritten_prompt") != row.get("prompt")
    ):
        raise ValueError("Native PE prompt differs from the exact saved reply.")
    if not isinstance(row.get("source_prompt"), str) or not row["source_prompt"].strip():
        raise ValueError("Native PE records retain their original source prompt.")
    ratio, follow = reply.get("wh_ratio") or "", reply.get("ratio_follow") or ""
    if bool(ratio) == bool(follow):
        raise ValueError("Native PE requires exactly one nonempty framing value.")
    if ratio and (not isinstance(ratio, str) or not re.fullmatch(r"[1-9][0-9]*:[1-9][0-9]*", ratio)):
        raise ValueError("Malformed native PE wh_ratio.")
    if follow:
        match = re.fullmatch(r"<image([1-9][0-9]*)>", follow) if isinstance(follow, str) else None
        if task != "edit" or not match or int(match[1]) > row.get("source_image_count", 0):
            raise ValueError("Native PE framing refers to an absent source image.")
    expected = {key: reply[key] for key in ("wh_ratio", "ratio_follow") if reply.get(key)}
    if row.get("native_framing") != expected:
        raise ValueError("Native framing differs from the saved official reply.")
    return reply


def preflight_joint_manifests(t2i_manifest, edit_manifest, approval_manifest):
    """Validate training authorization/record states before heavy model construction."""
    manifests = dict(t2i=t2i_manifest, edit=edit_manifest)
    approval = validate_training_approval(approval_manifest, manifests)
    counts = {}
    for task, path in manifests.items():
        count = 0
        for row in iter_manifest_rows(path):
            producer = row.get("conditioning_producer", {})
            kind = producer.get("kind", "NATIVE_OR_ECONOMY_PE")
            # The current unsplit Parquet corpus is authorized by its exact
            # external manifest hashes. Historical producers keep their split gate.
            if row.get("task") != task or (
                row.get("split") != "train" and not (kind == "NATIVE_PE" and row.get("split") is None)
            ):
                raise ValueError("Formal Qwen21 training requires task-correct train-split records.")
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError("Empty Qwen21 training prompt.")
            if kind == "NATIVE_PE":
                validate_native_pe_record(row)
            elif kind == "ORIGINAL_EDIT_INSTRUCTION":
                if task != "edit" or row.get("conditioning_status") != "original_edit_instruction_verified":
                    raise ValueError("Original edit instructions require their explicit verified producer state.")
                field = producer.get("source_field")
                if field not in {"ori_ins", "short_ins", "medium_ins", "long_ins", "short_ins_cn", "medium_ins_cn", "long_ins_cn"}:
                    raise ValueError("Unknown grounded original edit instruction field.")
                if (row["language"] == "zh") != field.endswith("_cn"):
                    raise ValueError("Original instruction language must match its actual source field.")
                if hashlib.sha256(row["prompt"].encode()).hexdigest() != producer.get("source_field_sha256"):
                    raise ValueError("Original instruction field hash changed.")
                if producer.get("authored") is not False or producer.get("native_pe_parity") is not False:
                    raise ValueError("Original instructions must not be mislabeled authored or native-PE output.")
                geometry = row.get("source_target_geometry", {})
                if geometry.get("source_size") != geometry.get("target_size") or not geometry.get("source_size"):
                    raise ValueError("This original-instruction policy admits aspect/size-matched pairs only.")
                if row.get("native_framing") != {"ratio_follow": "<image1>"}:
                    raise ValueError("Original instructions require explicit source-follow framing.")
            elif kind == "REVIEWED_LOCAL_PROMPT":
                if (
                    approval.get("scope") != "backend_smoke_only" or task != "t2i"
                    or row.get("conditioning_status") != "reviewed_local_prompt"
                    or producer.get("authored") is not True
                ):
                    raise ValueError("Authored local prompts are admitted only to explicitly reviewed backend smoke.")
                validate_reply_structure(row, dict(
                    rewritten_prompt=row["prompt"], **row.get("native_framing", {})
                ))
            elif kind == "NATIVE_OR_ECONOMY_PE":
                if row.get("pe_status") != "structured_reply_validated":
                    raise ValueError("Pending/unvalidated PE cannot be a formal training corpus.")
                validate_pe_provenance(task, row.get("pe_provenance", {}))
                context = None
                if row.get("source_bound_language_evidence") is not None:
                    from smd.networks.QwenImage21.source_bound_admission import approved_language_context

                    context = approved_language_context(row, approval)
                reply = validate_reply_structure(
                    row, row.get("pe_native_reply", {}), source_bound_language=context
                )
                if reply["rewritten_prompt"].strip() != row["prompt"].strip():
                    raise ValueError("Training prompt differs from its validated PE reply.")
            else:
                raise ValueError(f"Unsupported declared conditioning producer: {kind}")
            count += 1
        if not count:
            raise ValueError(f"Empty approved {task} manifest.")
        counts[task] = count
    if approval.get("scope") == "backend_smoke_only" and sum(counts.values()) > 16:
        raise ValueError("Backend-smoke approval cannot admit a full corpus.")
    return dict(approval=approval, rows=counts)


def make_inference_batch(
    prompt, source_images=None, *, wh_ratio=None, ratio_follow=None,
    output_resolution=None,
):
    """Ordered user inputs, explicitly not labeled PE-generated or training-approved."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("A nonempty user prompt is required.")
    images = list(source_images or ())
    if not all(isinstance(image, Image.Image) for image in images):
        raise TypeError("User inference source_images must be ordered PIL images.")
    framing = {}
    if wh_ratio:
        values = wh_ratio.split(":")
        if len(values) != 2 or not all(value.isdigit() and int(value) > 0 for value in values):
            raise ValueError("wh_ratio must be positive W:H.")
        framing["wh_ratio"] = wh_ratio
    if ratio_follow is not None:
        import re

        match = re.fullmatch(r"<image([1-9][0-9]*)>", ratio_follow)
        if not match or int(match[1]) > len(images):
            raise ValueError("ratio_follow must identify an existing ordered source image.")
        framing["ratio_follow"] = ratio_follow
    batch = dict(
        condition=[prompt], source_images=[image.copy() for image in images],
        task="edit" if images else "t2i", subtype="user_supplied",
        prompt_origin="user_supplied", native_framing=framing,
        qwen_inference_only=True, fname=["user-supplied"],
    )
    if output_resolution is not None:
        batch["output_resolution"] = output_resolution
    return batch


def iter_edit_records(shards, limit=None):
    """Read JSONL members sequentially; no extraction or target image decoding."""
    emitted = 0
    for shard in sorted(map(Path, shards)):
        with tarfile.open(shard, "r|") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".jsonl"):
                    continue
                stream = archive.extractfile(member)
                offset = 0
                for line_number, line in enumerate(stream, 1):
                    data_offset = member.offset_data + offset
                    offset += len(line)
                    row = json.loads(line)
                    if row.get("status") != "success":
                        continue
                    yield row, {
                        "shard": str(shard), "member": member.name, "line": line_number,
                        "shard_bytes": shard.stat().st_size,
                        "data_offset": data_offset, "data_bytes": len(line),
                    }
                    emitted += 1
                    if limit is not None and emitted >= limit:
                        return


def read_edit_reference(reference):
    path = Path(reference["shard"])
    if path.stat().st_size != reference["shard_bytes"]:
        raise ValueError("Edit source shard size changed since manifest creation.")
    if "data_offset" in reference:
        with path.open("rb") as stream:
            stream.seek(reference["data_offset"])
            return json.loads(stream.read(reference["data_bytes"]))
    with tarfile.open(path, "r:") as archive:
        stream = archive.extractfile(reference["member"])
        for number, line in enumerate(stream, 1):
            if number == reference["line"]:
                return json.loads(line)
    raise ValueError("Edit source record no longer exists.")


def source_digest(record):
    digest = hashlib.sha256()
    for value in (record.get("source_img", ""), record.get("edited_img", "")):
        for image in ([value] if isinstance(value, str) else value):
            digest.update(len(image).to_bytes(8, "big"))
            digest.update(image.encode("ascii"))
    return digest.hexdigest()


def manifest_source(row):
    if "source" in row:
        return row["source"]
    if row.get("task") == "t2i" and row.get("conditioning_producer", {}).get("kind") == "NATIVE_PE":
        validate_native_pe_record(row)
        group = row.get("source_group")
        if not isinstance(group, str) or not group.strip():
            raise ValueError("Native T2I records require original source-group provenance.")
        return dict(id=row["id"], source_group=group,
                    source_prompt_sha256=hashlib.sha256(row["source_prompt"].encode()).hexdigest(),
                    native_pe_model_revision=row["conditioning_producer"]["actual_model_revision"])
    keys = ("source_group", "accepted_artifact")
    if row["task"] == "t2i" and all(isinstance(row.get(key), str) and row[key].strip() for key in keys):
        return {key: row[key] for key in keys}
    raise ValueError("Qwen21 records require a source reference or T2I source-group/artifact provenance.")


def decode_sources(record):
    sources = record["source_img"]
    if isinstance(sources, str):
        sources = [sources]
    images = []
    for source in sources:
        if source.startswith("data:"):
            source = source.split(",", 1)[1]
        with Image.open(io.BytesIO(base64.b64decode(source, validate=True))) as image:
            # Native pipeline retains alpha in the VAE branch. Do not apply
            # old QwenImageEdit's RGB conversion, smart crop or 384px resize.
            images.append(image.convert("RGBA").copy())
    return images


def balanced_address(step, rank=0, world_size=1):
    """Same task on all ranks; exactly one t2i and one edit batch per pair."""
    if step < 0 or world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid sampler step/rank/world_size.")
    return ("t2i" if step % 2 == 0 else "edit"), (step // 2) * world_size + rank


class QwenImage21JointLoader:
    """Light loader over immutable manifests, compatible with SMD batch dicts.

    ``sampler_start_idx`` counts globally consumed samples, matching SMD's
    TrainingDataProgress. Source pointers stay on disk; images are not cached.
    """

    def __init__(
        self, t2i_manifest, edit_manifest, batch_size=1, sampler_start_idx=None,
        rank=None, world_size=None, require_ready=True, approval_manifest=None,
        pilot_allow_unreviewed=False, alpha_interleave=True,
    ):
        if batch_size != 1:
            raise ValueError(
                "The default Qwen21 iterator requires batch_size=1; use finite get_case "
                "with a homogeneous bucket sampler and collate_joint_cases for native microbatches."
            )
        if not require_ready and not pilot_allow_unreviewed:
            raise ValueError("Unready records require explicit pilot_allow_unreviewed=True; never use this for training.")
        self.pilot_only = pilot_allow_unreviewed
        self.approval = None
        if not pilot_allow_unreviewed:
            self.approval = preflight_joint_manifests(
                t2i_manifest, edit_manifest, approval_manifest
            )["approval"]
        import torch.distributed as dist

        initialized = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if rank is None and initialized else (rank or 0)
        self.world_size = dist.get_world_size() if world_size is None and initialized else (world_size or 1)
        consumed = sampler_start_idx or 0
        if consumed % self.world_size:
            raise ValueError("Global consumed-sample count must divide the resumed world size.")
        self.start = consumed // self.world_size
        self.rows = {}
        self.alpha_interleave = alpha_interleave
        for task, path in (("t2i", t2i_manifest), ("edit", edit_manifest)):
            self.rows[task] = list(iter_manifest_rows(path))
            if not self.rows[task]:
                raise ValueError(f"Empty {task} manifest.")
            for row in self.rows[task]:
                if row["task"] != task:
                    raise ValueError(f"Wrong task in {task} manifest.")
                if require_ready and row.get("pe_status") not in {"structured_reply_validated", "ready", "official_native_completed"} and row.get("conditioning_status") not in {"original_edit_instruction_verified", "reviewed_local_prompt"}:
                    raise ValueError("Manifest contains pending Qwen-specific PE; do not train on seed requests.")
        self._alpha_indices = [
            index for index, row in enumerate(self.rows["t2i"]) if row.get("subtype") == "transparent"
        ]
        self._ordinary_indices = [
            index for index, row in enumerate(self.rows["t2i"]) if row.get("subtype") != "transparent"
        ]

    def training_case_index(self, task, logical_index):
        """Rotate one alpha position per ten T2I conditions, without changing finite cases."""
        if (
            task != "t2i" or not self.alpha_interleave
            or not self._alpha_indices or not self._ordinary_indices
        ):
            return logical_index % len(self.rows[task])
        block, slot = divmod(logical_index, 10)
        alpha_slot = block % 10
        if slot == alpha_slot:
            return self._alpha_indices[block % len(self._alpha_indices)]
        ordinary = 9 * block + slot - int(slot > alpha_slot)
        return self._ordinary_indices[ordinary % len(self._ordinary_indices)]

    def get_case(self, case_index, task="edit"):
        if task not in self.rows or not 0 <= case_index < len(self.rows[task]):
            raise IndexError("Qwen21 finite case index/task is out of range.")
        row = self.rows[task][case_index]
        images = []
        if task == "edit":
            source = read_edit_reference(row["source"])
            if source_digest(source) != row["source_sha256"]:
                raise ValueError("Edit source content differs from its manifest digest.")
            images = decode_sources(source)
            producer = row.get("conditioning_producer", {})
            if producer.get("kind") == "ORIGINAL_EDIT_INSTRUCTION":
                if source.get(producer["source_field"]) != row["prompt"]:
                    raise ValueError("Actual source instruction differs from its reviewed manifest field.")
                with Image.open(io.BytesIO(base64.b64decode(source["edited_img"], validate=True))) as target:
                    if list(images[0].size) != row["source_target_geometry"]["source_size"] or list(target.size) != row["source_target_geometry"]["target_size"]:
                        raise ValueError("Actual source/target geometry changed.")
        return dict(
            condition=[row["prompt"]], source_images=images,
            task=task, subtype=row.get("subtype", task), language=row["language"],
            fname=[row["id"]], qwen_source=manifest_source(row),
            pe_native_reply=row.get("pe_native_reply", {}),
            native_framing=row.get("native_framing", row.get("pe_native_reply", {})),
            qwen_pilot_only=self.pilot_only,
            prompt_origin=(
                "original_edit_instruction" if row.get("conditioning_producer", {}).get("kind") == "ORIGINAL_EDIT_INSTRUCTION"
                else "reviewed_authored_smoke_prompt" if row.get("conditioning_producer", {}).get("kind") == "REVIEWED_LOCAL_PROMPT"
                else "native_pe" if row.get("conditioning_producer", {}).get("kind") == "NATIVE_PE"
                else "source_bound_pe" if row.get("pe_provenance") else "pending_source_request"
            ),
        )

    def __iter__(self):
        step = self.start
        while True:
            task, index = balanced_address(step, self.rank, self.world_size)
            yield self.get_case(self.training_case_index(task, index), task)
            step += 1


def select_inference_case(t2i_manifest, edit_manifest, approval_manifest, case_index, task="edit"):
    """Finite approved manifest case, using the same loader and source verification."""
    loader = QwenImage21JointLoader(
        t2i_manifest, edit_manifest, approval_manifest=approval_manifest, rank=0, world_size=1
    )
    batch = loader.get_case(case_index, task)
    batch["qwen_inference_only"] = True
    record = loader.rows[task][case_index]
    manifest = dict(
        schema="qwen_image_21.inference_case.v1", id=record["id"],
        task=task, case_index=case_index, prompt_origin=batch["prompt_origin"],
        source=batch["qwen_source"], source_sha256=record.get("source_sha256"),
        source_images=len(batch["source_images"]),
        native_framing=record.get("native_framing", record.get("pe_native_reply", {})),
        conditioning_producer=record.get("conditioning_producer"),
        approval_scope=loader.approval.get("scope"),
        approval_manifest=str(approval_manifest),
    )
    return batch, manifest


def collate_joint_cases(cases):
    """Collate nonempty raw ``get_case`` dicts without changing row ownership.

    A bucket sampler, not the public infinite iterator, chooses compatible
    cases. Preprocessing validates canvas, ordered source geometry and VLM
    slots before executing a genuine multi-example denoiser/Pivot forward.
    Original per-example provenance is retained in ``qwen_case_metadata``.
    A single case keeps the legacy public batch representation.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("Cannot collate an empty Qwen21 case batch.")
    for case in cases:
        if "qwen_cases" in case or not isinstance(case.get("condition"), (list, tuple)) or len(case["condition"]) != 1:
            raise ValueError("Qwen21 collation requires raw single-example case dicts.")
        if not isinstance(case["condition"][0], str):
            raise ValueError("Qwen21 case conditions must contain text.")
    if len(cases) == 1:
        return dict(cases[0])
    tasks = {case.get("task", "edit" if case.get("source_images") else "t2i") for case in cases}
    if len(tasks) != 1:
        raise ValueError("Qwen21 native microbatches must be task-homogeneous.")
    return dict(
        condition=[case["condition"][0] for case in cases],
        fname=[name for case in cases for name in case.get("fname", [])],
        task=tasks.pop(), qwen_cases=tuple(dict(case) for case in cases),
        qwen_pilot_only=any(case.get("qwen_pilot_only", False) for case in cases),
        qwen_inference_only=any(case.get("qwen_inference_only", False) for case in cases),
    )


def joint_case_geometry(case, output_resolution=None):
    """Return ``(target_CHW, ordered_source_HW)`` for raw-case bucketing.

    Uses exactly the existing canvas policy and native source resize rounding;
    no VLM/VAE encoding, crop, or image mutation is performed.
    """
    from smd.networks.QwenImageEdit.preprocessing import calculate_dimensions

    resolution = output_resolution or case.get("output_resolution") or 1024
    if resolution < 32 or resolution % 32:
        raise ValueError("Qwen21 output_resolution must be a positive multiple of 32.")
    images = case.get("source_images") or ()
    framing = case.get("native_framing", case.get("pe_native_reply", {}))
    if framing.get("wh_ratio"):
        numerator, denominator = map(int, framing["wh_ratio"].split(":"))
        ratio = numerator / denominator
    elif images:
        follow = framing.get("ratio_follow")
        index = int(follow.removeprefix("<image").removesuffix(">")) - 1 if follow else len(images) - 1
        if not 0 <= index < len(images):
            raise ValueError("ratio_follow must identify an existing ordered source image.")
        ratio = images[index].width / images[index].height
    else:
        ratio = 1.0
    width, height = calculate_dimensions(resolution * resolution, ratio)
    # Native source resizing does not clamp its rounded dimensions to 32.
    import math

    source_shapes = []
    for image in images:
        source_ratio = image.width / image.height
        source_width = math.sqrt(resolution * resolution * source_ratio)
        source_height = source_width / source_ratio
        source_shapes.append((round(source_height / 32) * 2, round(source_width / 32) * 2))
    return (64, height // 16, width // 16), tuple(source_shapes)


def joint_condition_signature(case):
    """Hashable exact batch key after canonical single-case preprocessing.

    Frozen encodes can be reused after bucketing. Raw geometry alone cannot
    predict VLM sequence lengths or certify positive/negative slot layouts.
    """
    from smd.networks.QwenImage21.conditioning import native_condition_layout

    return (
        tuple(case["qwen_input_shape"]), native_condition_layout(case["condition"]),
        native_condition_layout(case["neg_condition"]) if "neg_condition" in case else None,
    )


def preprocess_joint_batch(
    net, batch, negative_prompt=None, output_resolution=None, *, require_equal_sequence_length=True,
):
    """Shared-trainer dispatch, including homogeneous finite-case microbatches.

    Each frozen VLM/VAE encode remains canonical per-example. Only conditions
    are padded/stacked; student, teacher and Pivot consume the actual batch.
    Production defaults to equal encoded lengths for both CFG branches because
    right-padding changes native target RoPE. Explicitly disabling this uses
    native padded-batch semantics, NOT standalone per-example parity.
    """
    result = dict(batch)
    # Explicit isolated-candidate opt-in; canonical/exact-length defaults stay intact.
    native_padding = result.pop("qwen_native_padded_batch", False)
    if not isinstance(native_padding, bool):
        raise TypeError("qwen_native_padded_batch must be a boolean.")
    if native_padding:
        require_equal_sequence_length = False
    if result.get("qwen_pilot_only"):
        raise ValueError("Unreviewed Qwen21 pilot records are not a formal training input.")
    if result.get("qwen_inference_only") and getattr(net, "training", False):
        raise ValueError("User/inference-only cases cannot be used as formal training batches.")
    if result.get("qwen_validated_condition_cache"):
        if not isinstance(result.get("condition"), dict) or "qwen_input_shape" not in result:
            raise ValueError("Malformed validated native-condition cache.")
        return result
    if "qwen_cases" in result:
        from smd.networks.QwenImage21.conditioning import merge_conditions

        cases = result.pop("qwen_cases")
        if not cases:
            raise ValueError("Cannot preprocess an empty Qwen21 microbatch.")
        resolutions = [
            output_resolution or result.get("output_resolution")
            or case.get("output_resolution") or getattr(net, "conditioning_resolution", 1024)
            for case in cases
        ]
        geometry = [joint_case_geometry(case, resolution) for case, resolution in zip(cases, resolutions)]
        if any(value != geometry[0] for value in geometry[1:]):
            raise ValueError("Qwen21 microbatches require matching target and ordered source geometry/count.")
        prepared = [
            preprocess_joint_batch(
                net, case, negative_prompt, resolution,
                require_equal_sequence_length=require_equal_sequence_length,
            )
            for case, resolution in zip(cases, resolutions)
        ]
        result.pop("source_images", None)
        result["condition_raw"] = [prompt for case in prepared for prompt in case["condition_raw"]]
        result["qwen_input_shape"] = prepared[0]["qwen_input_shape"]
        result["canvas"] = prepared[0]["canvas"]
        result["condition"] = merge_conditions(
            [case["condition"] for case in prepared],
            require_equal_sequence_length=require_equal_sequence_length,
        )
        if negative_prompt is not None:
            result["neg_condition"] = merge_conditions(
                [case["neg_condition"] for case in prepared],
                require_equal_sequence_length=require_equal_sequence_length,
            )
        result["qwen_case_metadata"] = [
            {key: value for key, value in case.items() if key not in {"condition", "source_images"}}
            for case in cases
        ]
        return result
    output_resolution = (
        output_resolution or result.get("output_resolution")
        or getattr(net, "conditioning_resolution", 1024)
    )
    if output_resolution < 32 or output_resolution % 32:
        raise ValueError("Qwen21 output_resolution must be a positive multiple of 32.")
    images = result.pop("source_images", None) or None
    prompts = result["condition"]
    if isinstance(prompts, str):
        prompts = [prompts]
    if not isinstance(prompts, (list, tuple)) or len(prompts) != 1:
        raise ValueError("Use collate_joint_cases for multi-example Qwen21 dataset preprocessing.")
    result["condition_raw"] = prompts
    shape, _ = joint_case_geometry(dict(result, source_images=images, output_resolution=output_resolution))
    result["qwen_input_shape"] = list(shape)
    height, width = shape[-2] * 16, shape[-1] * 16
    result["canvas"] = dict(height=height, width=width)
    result["condition"] = net.conditioning.prepare(prompts, images, output_resolution)
    if negative_prompt is not None:
        result["neg_condition"] = net.conditioning.prepare(
            [negative_prompt] * len(prompts), images, output_resolution
        )
    return result


class QwenImage21CachedSmokeLoader(QwenImage21JointLoader):
    """Small approved engineering runs using the existing checked preview-cache format."""

    def __init__(self, *args, cache_manifest, cache_signature, **kwargs):
        from smd.callbacks.sampling.inputs.cache import read_cache
        from smd.networks.QwenImage21.network import MODEL_ID, MODEL_REVISION

        super().__init__(*args, **kwargs)
        if self.approval is None or self.approval.get("scope") != "backend_smoke_only":
            raise ValueError("This cache adapter is restricted to approved backend engineering smoke.")
        manifest, cases = read_cache(cache_manifest, expected_signature=cache_signature)
        if (
            manifest["model_source"].get("model_id") != MODEL_ID
            or manifest["model_source"].get("model_revision") != MODEL_REVISION
        ):
            raise ValueError("Backend smoke cache uses a different native encoder/VAE revision.")
        if manifest["source"].get("approval_sha256") != file_sha256(kwargs["approval_manifest"]):
            raise ValueError("Cached conditions were built for a different source approval.")
        self._cached = {case["fname"][0]: case for case in cases}
        expected = {row["id"] for rows in self.rows.values() for row in rows}
        if set(self._cached) != expected:
            raise ValueError("Condition cache/source manifest case sets differ.")
        self.cache_signature = cache_signature

    def get_case(self, case_index, task="edit"):
        if task not in self.rows or not 0 <= case_index < len(self.rows[task]):
            raise IndexError("Finite cache case index out of range.")
        result = dict(self._cached[self.rows[task][case_index]["id"]])
        result["qwen_validated_condition_cache"] = self.cache_signature
        return result
