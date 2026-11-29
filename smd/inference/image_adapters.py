# SPDX-License-Identifier: Apache-2.0
"""Load native MOSS-Image and Qwen-Image-2.1 student adapters."""

import hashlib
import json

import torch
from safetensors.torch import load_file


_REPLACEMENTS = {
    "moss_image": "final_norm_video.weight",
    "qwen_image_21": "norm_out.linear.weight",
}


def read_adapter_config(directory, metadata):
    config = json.loads((directory / "adapter_config.json").read_text())
    if config.get("format") != "smd_lora" or config.get("base_model") != metadata["model_id"]:
        raise ValueError("The adapter configuration must match the pinned SMD base model.")
    replacement = _REPLACEMENTS[metadata["network_family"]]
    if config.get("saved_replacements") != [replacement]:
        raise ValueError(f"The adapter must include the trained {replacement} tensor.")
    for key in ("r", "lora_alpha"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"Invalid adapter configuration value for {key}.")
    return config


def load_student_adapter(transformer, directory, metadata, config):
    filename = metadata["weights"]
    if filename not in {"smd_lora.safetensors", "lora.safetensors"}:
        raise ValueError("Expected a native SMD adapter filename.")
    weights = directory / filename
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["weights_sha256"]:
            raise ValueError("Student adapter SHA-256 mismatch.")
    state = {
        name.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        ): value
        for name, value in load_file(weights).items()
    }
    parameters = dict(transformer.named_parameters())
    expected = {name for name in parameters if ".lora_A." in name or ".lora_B." in name}
    expected.update(config["saved_replacements"])
    if state.keys() != expected:
        raise ValueError("The adapter tensors do not match the native model parameters.")
    with torch.no_grad():
        for name, value in state.items():
            target = parameters[name]
            if target.shape != value.shape or target.dtype != value.dtype or not torch.isfinite(value).all():
                raise ValueError(f"Invalid shape, dtype, or values for {name}.")
            target.copy_(value)
