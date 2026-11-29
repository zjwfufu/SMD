# SPDX-License-Identifier: Apache-2.0
"""Thin conditioning adapter; all model-specific preprocessing stays native."""

from __future__ import annotations

import torch


def native_condition_layout(condition):
    """Hashable single-example layout for exact native-equivalent buckets.

    Include both positive and negative layouts, plus target CHW, in a sampler's
    bucket key. Sequence length is essential: native shared RoPE counts padded
    text before positioning the target image.
    """
    embeds, _ = condition["cond"]
    mask = condition["image_pad_mask"]
    if embeds.ndim != 3 or embeds.shape[0] != 1 or mask.shape != embeds.shape[:2]:
        raise ValueError("Native layout metadata requires one aligned encoded example.")
    return (
        embeds.shape[1], tuple(mask[0].bool().nonzero(as_tuple=True)[0].tolist()),
        tuple(tuple(source.shape[1:]) for source in condition["source_latents"]),
    )


def merge_conditions(conditions, *, require_equal_sequence_length=False):
    """Right-pad canonical single-example conditions for one native DiT batch.

    Source count, ordered source BCHW geometry, and image-slot positions must
    agree. Padding is text-only; it never creates or moves an image slot.
    Native RoPE uses the padded sequence length for the target frame position,
    just as native batched prompt encoding does. Set require_equal_sequence_length
    for equivalence to independently encoded, unpadded examples (training does).
    """
    conditions = list(conditions)
    if not conditions:
        raise ValueError("Cannot merge an empty Qwen21 condition batch.")
    embeddings, masks, slots, sources = [], [], [], []
    for condition in conditions:
        if set(condition) != {"cond", "image_pad_mask", "source_latents"}:
            raise ValueError("Expected canonical Qwen21 condition fields.")
        embed, mask = condition["cond"]
        image_mask = condition["image_pad_mask"]
        source = condition["source_latents"]
        if embed.ndim != 3 or embed.shape[0] != 1 or embed.shape[1] == 0:
            raise ValueError("Merge requires nonempty single-example VLM embeddings.")
        if image_mask.shape != embed.shape[:2] or (mask is not None and mask.shape != embed.shape[:2]):
            raise ValueError("Qwen21 masks must align with their VLM embeddings.")
        for value in (mask, image_mask):
            if value is not None and not torch.all((value == 0) | (value == 1)):
                raise ValueError("Qwen21 condition masks must be binary.")
            if value is not None and value.device != embed.device:
                raise ValueError("Qwen21 embeddings and masks must share a device.")
        mask = torch.ones_like(image_mask, dtype=torch.bool) if mask is None else mask.bool()
        image_mask = image_mask.bool()
        if torch.any(image_mask & ~mask):
            raise ValueError("Native image slots cannot be masked as text padding.")
        if not isinstance(source, (tuple, list)):
            raise TypeError("source_latents must be an ordered tuple of BCHW tensors.")
        for latent in source:
            if latent.ndim != 4 or latent.shape[:2] != (1, 64):
                raise ValueError("Merge requires single-example 64-channel source BCHW latents.")
            if any(size < 2 or size % 2 for size in latent.shape[-2:]):
                raise ValueError("Native source latent geometry must be positive and even.")
            if latent.device != embed.device or latent.dtype != embed.dtype:
                raise ValueError("Qwen21 source latents and embeddings must share device and dtype.")
        if int(image_mask.sum()) * 4 != sum(latent.shape[-2] * latent.shape[-1] for latent in source):
            raise ValueError("Every source latent must occupy exactly its native VLM image slots.")
        if embeddings and (embed.shape[2:] != embeddings[0].shape[2:] or
                           embed.device != embeddings[0].device or embed.dtype != embeddings[0].dtype):
            raise ValueError("Qwen21 batch embeddings must share width, device and dtype.")
        if sources and [value.shape for value in source] != [value.shape for value in sources[0]]:
            raise ValueError("Qwen21 batches require the same ordered source geometry and count.")
        embeddings.append(embed)
        masks.append(mask)
        slots.append(image_mask)
        sources.append(source)
    length = max(embed.shape[1] for embed in embeddings)
    if require_equal_sequence_length and any(embed.shape[1] != length for embed in embeddings):
        raise ValueError(
            "Exact native-equivalent batches require equal VLM sequence length: text padding "
            "changes target RoPE. Bucket by positive and negative native_condition_layout."
        )
    padded_slots = [torch.nn.functional.pad(value, (0, length - value.shape[1])) for value in slots]
    if any(not torch.equal(padded_slots[0], value) for value in padded_slots[1:]):
        raise ValueError("Native Qwen21 batches require a shared image-slot layout.")
    text_mask = torch.cat([
        torch.nn.functional.pad(value, (0, length - value.shape[1])) for value in masks
    ])
    return dict(
        cond=(torch.cat([
            torch.nn.functional.pad(value, (0, 0, 0, length - value.shape[1])) for value in embeddings
        ]), None if text_mask.all() else text_mask),
        image_pad_mask=torch.cat(padded_slots),
        source_latents=tuple(torch.cat([source[index] for source in sources]) for index in range(len(sources[0]))),
    )


class QwenImage21Conditioning:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    @torch.no_grad()
    def prepare(self, prompts, images=None, output_resolution=1024):
        if isinstance(prompts, str):
            prompts = [prompts]
        if not prompts or not all(isinstance(prompt, str) for prompt in prompts):
            raise ValueError("Qwen21 conditioning requires a nonempty sequence of text prompts.")
        if len(prompts) > 1:
            if not images:
                image_groups = [None] * len(prompts)
            elif len(images) == len(prompts) and all(isinstance(group, (list, tuple)) for group in images):
                image_groups = images
            else:
                raise ValueError("Batched editing requires an ordered source-image list per prompt; no shared images.")
            # Native encode_prompt accepts one shared image list, not per-sample
            # ownership. Encode canonically first; only the frozen work is serial.
            return merge_conditions([
                self.prepare(prompt, group, output_resolution)
                for prompt, group in zip(prompts, image_groups)
            ])
        if images and isinstance(images[0], (list, tuple)):
            if len(images) != 1:
                raise ValueError("Expected one source-image list for one prompt.")
            images = images[0]
        input_images, vae_images = None, []
        if images:
            from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

            input_images = []
            for image in images:
                # Match native pipeline: no additional EXIF transpose or crop.
                image = image.convert("RGBA")
                width, height, _ = calculate_dimensions(
                    output_resolution * output_resolution, image.width / image.height
                )
                processor = self.pipeline.processor.image_processor
                minimum_area = getattr(processor, "size", {}).get("shortest_edge", 0)
                if width * height < minimum_area:
                    raise ValueError(
                        "Native Qwen21 source resize falls below the VLM minimum pixel area, "
                        "which otherwise misaligns image slots and VAE tokens. "
                        "Use output_resolution>=512; no implicit source-resize change is applied."
                    )
                input_images.append(self.pipeline.image_processor.resize(image, width=width, height=height))
                vae_images.append(
                    self.pipeline.image_processor.preprocess(image, width=width, height=height).unsqueeze(2)
                )
        embeds, text_mask, image_mask = self.pipeline.encode_prompt(
            prompt=prompts, image=input_images, device=self.pipeline._execution_device,
            num_images_per_prompt=1,
        )
        sources = tuple(
            self.pipeline._encode_vae_image(
                image.to(device=embeds.device, dtype=embeds.dtype), generator=None
            ).squeeze(2)
            for image in vae_images
        )
        return dict(cond=(embeds, text_mask), image_pad_mask=image_mask, source_latents=sources)

    def encode(self, conditioning=None, precision=torch.float32, images=None, **kwargs):
        if kwargs:
            raise TypeError(f"Unexpected Qwen21 encoding arguments: {sorted(kwargs)}")
        condition = self.prepare(conditioning, images)
        condition["cond"] = (condition["cond"][0].to(precision), condition["cond"][1])
        return condition

    def decode(self, latent_images):
        vae = self.pipeline.vae
        latents = latent_images.unsqueeze(2).to(vae.dtype)
        mean = latents.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = latents.new_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
        # Four decoded channels are retained; alpha is not a checkerboard RGB proxy.
        return vae.decode(latents * std + mean, return_dict=False)[0][:, :, 0]

    def to(self, *args, **kwargs):
        # Qwen3-VL's FP32 rotary buffers are precision-sensitive. The loader
        # already chose parameter dtypes; a blanket cast would round buffers.
        encoder = self.pipeline.text_encoder
        device = torch.empty(0, device=encoder.device).to(*args, **kwargs).device
        encoder.to(device=device)
        return self


class QwenImage21VAE(QwenImage21Conditioning):
    """Match SMD's independent VAE movement/offload contract."""

    def encode(self, real_images, mode="argmax"):
        if mode != "argmax":
            raise ValueError("Qwen21 native image conditioning uses deterministic posterior mode.")
        if real_images.shape[1] != 4:
            raise ValueError("Qwen21 native VAE input must retain all four RGBA channels.")
        return self.pipeline._encode_vae_image(real_images.unsqueeze(2), generator=None).squeeze(2)

    def to(self, *args, **kwargs):
        vae = self.pipeline.vae
        device = torch.empty(0, device=vae.device).to(*args, **kwargs).device
        vae.to(device=device)
        return self
