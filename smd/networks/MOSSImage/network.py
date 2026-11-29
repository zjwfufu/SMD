# SPDX-License-Identifier: Apache-2.0
"""MOSS-Image's native masked text, patchified latents and FP32 flow contract."""

from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2
from huggingface_hub import snapshot_download
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModel, AutoTokenizer

from smd.networks.network import SMDNetwork
from smd.utils.basic_utils import str2bool
from smd.utils.distributed.fsdp import apply_fsdp_checkpointing
from smd.utils.hf_utils import get_hf_cache_dir, safe_load_from_pretrained

from .pipeline_moss_image import MOSSImagePipeline, MOSSImageScheduler, MOSSImageTransformer, _Block, _TextBlock
from .turbo import decode_latents

MOSS_MODEL_ID = "OpenMOSS-Team/MOSS-Image-SFT"
MOSS_REVISION = "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"


def native_fsdp_options(options):
    """Keep native BF16 parameters independently of the FP32 trajectory state."""
    options = dict(options)
    policy = options.get("mp_policy")
    options["mp_policy"] = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=policy.reduce_dtype if policy is not None else torch.float32,
        cast_forward_inputs=False,
    )
    return options


def component_options(model_id, model_revision=None):
    revision = model_revision or (MOSS_REVISION if model_id == MOSS_MODEL_ID else None)
    return {"cache_dir": get_hf_cache_dir(model_id), "revision": revision}


class MOSSImageTextEncoder:
    def __init__(self, model_id=MOSS_MODEL_ID, model_revision=None):
        import os

        options = component_options(model_id, model_revision)
        # AutoTokenizer's Hub/subfolder fallback looks for a nonexistent model
        # config beside this tokenizer. Resolve the pinned local files first.
        root = model_id if Path(model_id).is_dir() else snapshot_download(
            model_id, allow_patterns=["tokenizer/*"],
            local_files_only=str2bool(os.getenv("LOCAL_FILES_ONLY", "false")), **options,
        )
        tokenizer = safe_load_from_pretrained(
            AutoTokenizer.from_pretrained, str(Path(root) / "tokenizer"), subfolder="", **options,
        )
        encoder = safe_load_from_pretrained(
            AutoModel.from_pretrained, model_id, subfolder="text_encoder",
            dtype=torch.bfloat16, **options,
        ).eval().requires_grad_(False)
        self.pipeline = MOSSImagePipeline(None, MOSSImageScheduler(), encoder, tokenizer, None)
        self.text_encoder = encoder

    def encode(self, conditioning, precision=None, max_sequence_length=4096):
        if not 1 <= max_sequence_length <= 4096:
            raise ValueError("MOSS max_sequence_length must be between 1 and 4096.")
        # Keep the native unpadded Qwen3.5 forwards and thinking-enabled template.
        with torch.autocast(device_type=self.text_encoder.device.type, enabled=False):
            embeds, mask = self.pipeline.encode_prompt(conditioning, max_sequence_length)
        return embeds.to(dtype=precision or embeds.dtype), mask

    def to(self, *args, **kwargs):
        # Qwen3.5 retains FP32 GDN parameters at load time. A blanket BF16 cast
        # destroys them, even if they are promoted back to FP32 afterward.
        device = torch.empty(0, device=self.text_encoder.device).to(*args, **kwargs).device
        self.text_encoder.to(device=device)
        return self


class MOSSImageImageEncoder:
    def __init__(self, model_id=MOSS_MODEL_ID, model_revision=None):
        self.vae = safe_load_from_pretrained(
            AutoencoderKLFlux2.from_pretrained, model_id, subfolder="vae",
            torch_dtype=torch.float32, **component_options(model_id, model_revision),
        ).eval().requires_grad_(False)

    def encode(self, images):
        with torch.autocast(device_type=self.vae.device.type, enabled=False):
            z = self.vae.encode(images.to(self.vae.device, torch.float32)).latent_dist.sample()
            b, c, h, w = z.shape
            z = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
            z = z.reshape(b, c * 4, h // 2, w // 2)
            mean = self.vae.bn.running_mean.to(z).view(1, -1, 1, 1)
            std = (self.vae.bn.running_var + self.vae.config.batch_norm_eps).sqrt().to(z).view(1, -1, 1, 1)
            return (z - mean) / std

    def decode(self, latents):
        return decode_latents(self.vae, latents)

    def to(self, *args, **kwargs):
        # The upstream decoder is FP32 even when the denoiser is BF16.
        device = torch.empty(0, device=self.vae.device).to(*args, **kwargs).device
        self.vae.to(device=device)
        return self


class MOSSImage(SMDNetwork):
    network_family = "moss_image"
    export_explicit_sigma_grid = True

    def __init__(
        self, model_id=MOSS_MODEL_ID, model_revision=None, load_pretrained=True,
        net_pred_type="flow", schedule_type="rf", disable_grad_ckpt=False,
        use_lora=False, lora_rank=128, lora_alpha=None, lora_dropout=0.0,
        lora_target_modules=None, parallel_batch=False, **kwargs,
    ):
        super().__init__(net_pred_type=net_pred_type, schedule_type=schedule_type, **kwargs)
        self.model_id, self.model_revision = model_id, model_revision
        self.use_lora, self.lora_rank = use_lora, lora_rank
        self.lora_alpha = lora_rank if lora_alpha is None else lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        self._disable_grad_ckpt = disable_grad_ckpt
        self._lora_attached = False
        options = component_options(model_id, model_revision)
        if load_pretrained and not self._is_in_meta_context():
            self.transformer = safe_load_from_pretrained(
                MOSSImageTransformer.from_pretrained, model_id, subfolder="transformer",
                torch_dtype=torch.bfloat16, **options,
            )
        else:
            config = safe_load_from_pretrained(
                MOSSImageTransformer.load_config, model_id, subfolder="transformer", **options,
            )
            self.transformer = MOSSImageTransformer.from_config(config)
        self.transformer.use_serial_reference = not parallel_batch

    def get_inference_module(self):
        return self.transformer

    def get_noise_scheduler_snapshot(self):
        return {
            "type": "flow_match_euler", "schedule_type": "rf", "network_family": self.network_family,
            "state_precision": "float32", "denoiser_precision": "bfloat16",
            "vae_precision": "float32", "timestep_scale": 1000,
        }

    def visualization_decoder_spec(self):
        return {
            "target": "smd.networks.MOSSImage.network.MOSSImageImageEncoder",
            "kwargs": {"model_id": self.model_id, "model_revision": self.model_revision},
        }

    @property
    def effective_lora_target_modules(self):
        return self.lora_target_modules or [
            "proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down",
            "final_linear_video", "shared_block_modulation", "video_head_modulation",
        ]

    def attach_lora(self):
        if not self.use_lora:
            return
        if self._lora_attached:
            raise RuntimeError("attach_lora() called twice.")
        self.transformer = self.attach_lora_to_module(
            self.transformer, rank=self.lora_rank, alpha=self.lora_alpha, dropout=self.lora_dropout,
        )
        self._lora_attached = True

    def fully_shard(self, **kwargs):
        kwargs = native_fsdp_options(kwargs)
        if not self._disable_grad_ckpt:
            apply_fsdp_checkpointing(
                self.transformer, check_fn=lambda block: isinstance(block, (_Block, _TextBlock)),
            )
        for block in self.transformer.text_embedder.blocks:
            fully_shard(block, **kwargs)
        for block in self.transformer.layers:
            fully_shard(block, **kwargs)
        fully_shard(self.transformer, **kwargs)

    def init_preprocessors(self):
        if not hasattr(self, "text_encoder"):
            self.text_encoder = MOSSImageTextEncoder(self.model_id, self.model_revision)
        if not hasattr(self, "vae"):
            self.vae = MOSSImageImageEncoder(self.model_id, self.model_revision)

    def to(self, *args, **kwargs):
        parameter = next(self.transformer.parameters())
        device = torch.empty(0, device=parameter.device).to(*args, **kwargs).device
        super().to(device=device, dtype=torch.bfloat16)
        for name in ("text_encoder", "vae"):
            if hasattr(self, name):
                getattr(self, name).to(*args, **kwargs)
        return self

    def forward(self, x_t, t, condition=None, fwd_pred_type=None, skip_layers=None, return_logvar=False, **kwargs):
        if kwargs.get("guidance") is not None:
            raise ValueError("MOSS-Image has no embedded guidance input; configure explicit teacher CFG instead.")
        if return_logvar:
            raise ValueError("MOSS-Image does not implement an adaptive log-variance head.")
        if not isinstance(condition, (tuple, list)) or len(condition) != 2:
            raise TypeError("MOSS condition must be (prompt_embeds, binary_attention_mask).")
        embeds, mask = condition
        prediction = self.transformer(
            x_t, t.float() * 1000, embeds, mask, skip_layers=skip_layers,
        ).sample.float()
        return self.noise_scheduler.convert_model_output(
            x_t, prediction, t, src_pred_type=self.net_pred_type,
            target_pred_type=fwd_pred_type or self.net_pred_type,
        )

    @torch.no_grad()
    def sample(
        self, noise, condition=None, neg_condition=None, guidance_scale=3.0,
        num_steps=50, uncond_skip_layers=(22,), **kwargs,
    ):
        if guidance_scale != 1 and neg_condition is None:
            raise ValueError("MOSS CFG sampling requires negative text conditions.")
        if not isinstance(condition, (tuple, list)) or len(condition) != 2:
            raise TypeError("MOSS sampling requires (prompt_embeds, binary_attention_mask).")
        if "skip_layers" in kwargs:
            uncond_skip_layers = kwargs.pop("skip_layers")
        pipeline = MOSSImagePipeline(self.transformer, MOSSImageScheduler())
        pipeline.set_progress_bar_config(disable=True)
        return pipeline(
            prompt_embeds=condition[0], prompt_attention_mask=condition[1],
            negative_prompt_embeds=neg_condition[0] if neg_condition is not None else None,
            negative_prompt_attention_mask=neg_condition[1] if neg_condition is not None else None,
            latents=noise, height=noise.shape[-2] * 16, width=noise.shape[-1] * 16,
            guidance_scale=guidance_scale, num_inference_steps=num_steps,
            uncond_skip_layers=uncond_skip_layers, output_type="latent", **kwargs,
        ).images
