# SPDX-License-Identifier: Apache-2.0
"""Standalone MOSS student inference; this module has no SMD runtime imports."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from .pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer


def decode_latents(vae, latents):
    with torch.autocast(device_type=vae.device.type, enabled=False):
        z = latents.to(device=vae.device, dtype=torch.float32)
        bn = vae.bn
        z = z * (bn.running_var + vae.config.batch_norm_eps).sqrt().to(z).view(1, -1, 1, 1)
        z = z + bn.running_mean.to(z).view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
        z = z.reshape(b, c // 4, 2 * h, 2 * w)
        decoded = vae.decode(z, return_dict=False)[0]
        if not torch.isfinite(decoded).all():
            raise RuntimeError("Nonfinite MOSS VAE output before clamping.")
        return decoded.clamp(-1, 1)


def validate_metadata(metadata):
    if metadata.get("network_family") != "moss_image":
        raise ValueError("Expected MOSS-Image sampling metadata.")
    if not metadata.get("model_id") or not metadata.get("model_revision"):
        raise ValueError("The exact base model identity and revision are required.")
    if metadata["noise_scheduler"].get("state_precision") != "float32":
        raise ValueError("MOSS students require FP32 trajectory states.")
    schedule = metadata["noise_scheduler"]
    if (
        schedule.get("denoiser_precision") != "bfloat16" or schedule.get("vae_precision") != "float32"
        or schedule.get("timestep_scale") != 1000 or schedule.get("dynamic_shift", False)
    ):
        raise ValueError("Unsupported MOSS precision, timestep scale or dynamic sampling protocol.")
    sampler = metadata["sampler"]
    if sampler.get("type") != "flow_match_euler_student":
        raise ValueError("Unsupported MOSS student sampler.")
    if sampler.get("embedded_guidance_scale") is not None:
        raise ValueError("MOSS students do not use embedded guidance.")
    grid = torch.tensor(sampler["sigma_grid"], dtype=torch.float64)
    if (
        grid.ndim != 1 or len(grid) != sampler["student_sample_steps"] + 1
        or not torch.isfinite(grid).all() or not torch.all(grid[:-1] > grid[1:])
        or grid[0] > 1 or grid[-1] != 0
    ):
        raise ValueError("Invalid explicit student sigma grid.")
    return grid


class MOSSImageTurboPipeline(MOSSImagePipeline):
    @classmethod
    def from_student_pretrained(cls, model, *, device="cuda", local_files_only=False):
        root = Path(model)
        if not root.is_dir():
            root = Path(snapshot_download(model, local_files_only=local_files_only))
        metadata = json.loads((root / "sampling.json").read_text())
        validate_metadata(metadata)
        base = Path(snapshot_download(
            metadata["model_id"], revision=metadata["model_revision"],
            allow_patterns=["tokenizer/*", "text_encoder/*", "vae/*"],
            local_files_only=local_files_only,
        ))
        transformer = MOSSImageTransformer.from_pretrained(
            root, torch_dtype=torch.bfloat16, local_files_only=True,
        ).eval().requires_grad_(False)
        tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
        text_encoder = AutoModel.from_pretrained(
            base / "text_encoder", dtype=torch.bfloat16, local_files_only=True,
        ).eval().requires_grad_(False)
        vae = AutoencoderKLFlux2.from_pretrained(
            base / "vae", torch_dtype=torch.float32, local_files_only=True,
        ).eval().requires_grad_(False)
        pipe = cls(transformer, MOSSImageScheduler(), text_encoder, tokenizer, vae)
        pipe.sampling_metadata = metadata
        # Do not cast Qwen's retained FP32 parameters or the decoder to BF16.
        return pipe.to(device)

    @torch.no_grad()
    def __call__(
        self, prompt=None, *, prompt_embeds=None, prompt_attention_mask=None,
        height=None, width=None, generator=None, latents=None, output_type="pil", return_dict=True,
    ):
        grid = validate_metadata(self.sampling_metadata).to(self._execution_device)
        shape = self.sampling_metadata["sampler"]["input_shape"]
        height = shape[-2] * 16 if height is None else height
        width = shape[-1] * 16 if width is None else width
        if height <= 0 or width <= 0 or height % 16 or width % 16:
            raise ValueError("height and width must be positive multiples of 16.")
        if (prompt is None) == (prompt_embeds is None):
            raise ValueError("Provide exactly one of prompt and prompt_embeds.")
        if output_type not in {"pil", "np", "pt", "latent"}:
            raise ValueError("output_type must be pil, np, pt or latent.")
        if prompt_embeds is None:
            prompt_embeds, prompt_attention_mask = self.encode_prompt(prompt)
        prompt_embeds = prompt_embeds.to(self._execution_device)
        if prompt_attention_mask is not None:
            prompt_attention_mask = prompt_attention_mask.to(self._execution_device)
        batch = prompt_embeds.shape[0]
        latent_shape = (batch, self.transformer.config.latent_channels, height // 16, width // 16)
        if latents is None:
            latents = randn_tensor(
                latent_shape, generator=generator, device=self._execution_device, dtype=torch.float32,
            )
        elif tuple(latents.shape) != latent_shape:
            raise ValueError(f"latents must have shape {latent_shape}.")
        state = (latents.to(self._execution_device).double() * grid[0]).float()
        for index in self.progress_bar(range(len(grid) - 1)):
            timestep = grid[index].float().expand(batch) * 1000
            velocity = self.transformer(state, timestep, prompt_embeds, prompt_attention_mask).sample.float()
            state = state + velocity * (grid[index + 1] - grid[index]).float()
        if not torch.isfinite(state).all():
            raise RuntimeError("Nonfinite MOSS student output.")
        images = state if output_type == "latent" else self.image_processor.postprocess(
            decode_latents(self.vae, state), output_type=output_type,
        )
        self.maybe_free_model_hooks()
        return ImagePipelineOutput(images=images) if return_dict else (images,)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    pipe = MOSSImageTurboPipeline.from_student_pretrained(args.weights, local_files_only=args.local_files_only)
    # Match infer.py's CUDA generator rather than the upstream CPU-noise example.
    generator = torch.Generator(device=pipe._execution_device).manual_seed(args.seed)
    image = pipe(
        args.prompt, generator=generator, height=args.height, width=args.width,
    ).images[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)


if __name__ == "__main__":
    main()
