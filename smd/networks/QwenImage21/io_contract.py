# SPDX-License-Identifier: Apache-2.0
"""Declarative shared-registry entry; importing this never mutates the registry."""

from smd.networks.io_contract import NetworkIOContract, TensorSpec


QWEN_IMAGE_21_IO_CONTRACT = NetworkIOContract(
    network_family="qwen_image_21",
    source="QwenImage21Conditioning.prepare -> QwenImage21.native_inputs",
    condition_container="dict(cond=(prompt_embeds, optional_text_mask), image_pad_mask, source_latents=tuple)",
    batch_semantics="tensor_batch_dim0",
    condition_leaves=(
        TensorSpec("prompt_embeds", ("B", "S", 4096), "floating", "native pre-final-norm Qwen3-VL embeddings"),
        TensorSpec("text_mask", ("B", "S"), "optional bool/int", "None when no text padding"),
        TensorSpec("image_pad_mask", ("B", "S"), "bool", "VLM image slots before target slots are appended"),
        TensorSpec("source_latents[i]", ("B", 64, "Hi/16", "Wi/16"), "floating", "all normalized RGBA source latents"),
    ),
    latent=TensorSpec("x_t", ("B", 64, "H/16", "W/16"), "floating", "unpatched, per-channel normalized native latent"),
    accepts=("dict",),
    notes=(
        "All auxiliary tensors already ride inside the condition container; extra_inputs is intentionally empty.",
        "Source tokens precede target tokens; predictions slice the target tail.",
        "Batch size one for unrelated edit layouts; masks may not be dropped or independently trimmed.",
        "CFG has no older-Qwen norm rescaling. Native defaults to CFG=1.",
    ),
)
