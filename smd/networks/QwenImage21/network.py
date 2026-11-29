# SPDX-License-Identifier: Apache-2.0
"""SMD adapter for the native, single-stream Qwen-Image-2.1 denoiser.

No upstream checkout is imported. Native prompt templates, image processing,
RGBA VAE, and scheduler stay owned by the installed Diffusers pipeline.

Uncached native forward is the canonical training/reference path. The native
BF16 prefix-cache optimization changes GEMM row geometry and can change
rounding on CUDA; it is not promised to be bitwise equivalent to this path.
"""

from __future__ import annotations

import torch

from smd.networks.QwenImage.network import QwenImage
from smd.networks.io_contract import unpack_condition_container
from smd.networks.network import SMDNetwork
from smd.networks.noise_schedule import RFNoiseSchedule
from smd.utils.distributed.fsdp import apply_fsdp_checkpointing


MODEL_ID = "Qwen/Qwen-Image-2.1"
MODEL_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"


class QwenImage21NoiseSchedule(RFNoiseSchedule):
    """Retain shared RF algebra but count native unpatched spatial tokens."""

    def compute_shift(self, spatial_shape):
        height, width = spatial_shape[-2:]
        return super().compute_shift((*spatial_shape[:-2], 2 * height, 2 * width))


def native_pipeline_class():
    try:
        from diffusers import QwenImage21Pipeline
    except ImportError as exc:
        raise ImportError(
            "Qwen-Image-2.1 needs Diffusers with QwenImage21Pipeline "
            "(upstream PR #14804), not the older QwenImagePipeline. "
            "Install into an isolated environment; do not upgrade an active training environment."
        ) from exc
    return QwenImage21Pipeline


class QwenImage21(QwenImage):
    """Reuse Qwen SMD LoRA/export interfaces, but never its dual-stream math."""

    network_family = "qwen_image_21"
    MODEL_ID = MODEL_ID

    def set_noise_schedule(self, schedule_type=None, **kwargs):
        if schedule_type is not None:
            self.schedule_type = schedule_type
        if self.schedule_type != "rf":
            raise ValueError("Native Qwen21 uses rectified flow.")
        self.noise_scheduler = QwenImage21NoiseSchedule(**kwargs)

    def __init__(
        self, model_id=MODEL_ID, model_revision=MODEL_REVISION, *, transformer=None,
        load_pretrained=True, disable_grad_ckpt=False, use_lora=False,
        lora_rank=256, lora_alpha=None, lora_dropout=0.0,
        lora_target_modules=None, cache_dir=None, local_files_only=True,
        torch_dtype=torch.bfloat16,
        conditioning_resolution=1024,
        net_pred_type="flow", schedule_type="rf", **schedule_kwargs,
    ):
        SMDNetwork.__init__(
            self, net_pred_type=net_pred_type, schedule_type=schedule_type, **schedule_kwargs
        )
        self.model_id, self.model_revision = model_id, model_revision
        if conditioning_resolution < 32 or conditioning_resolution % 32:
            raise ValueError("conditioning_resolution must be a positive multiple of 32.")
        self.conditioning_resolution = int(conditioning_resolution)
        self.cache_dir, self.local_files_only = cache_dir, local_files_only
        self.use_lora, self.lora_rank = use_lora, lora_rank
        self.lora_alpha = lora_rank if lora_alpha is None else lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules or [
            "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out",
        ]
        self._lora_attached = False
        self._disable_grad_ckpt = disable_grad_ckpt
        if transformer is None:
            native_pipeline_class()
            from diffusers import QwenImage21Transformer2DModel

            opts = dict(
                revision=model_revision, subfolder="transformer", cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
            if load_pretrained and not self._is_in_meta_context():
                transformer = QwenImage21Transformer2DModel.from_pretrained(
                    model_id, torch_dtype=torch_dtype, **opts
                )
            else:
                config = QwenImage21Transformer2DModel.load_config(model_id, **opts)
                transformer = QwenImage21Transformer2DModel.from_config(config)
        self.transformer = transformer
        if hasattr(transformer, "enable_gradient_checkpointing"):
            if disable_grad_ckpt:
                transformer.disable_gradient_checkpointing()
            else:
                transformer.enable_gradient_checkpointing()

    @property
    def effective_lora_target_modules(self):
        return list(self.lora_target_modules)

    @staticmethod
    def _pack_latents(latents):
        if latents.ndim != 4:
            raise ValueError("Qwen21 SMD latents must be BCHW, with 64 unpatched channels.")
        return latents.flatten(2).transpose(1, 2)

    @staticmethod
    def _unpack_latents(tokens, height, width):
        if tokens.shape[1] != height * width:
            raise ValueError("Qwen21 token count does not match the unpatched spatial shape.")
        return tokens.transpose(1, 2).reshape(tokens.shape[0], -1, height, width)

    def native_inputs(self, x_t, t, condition):
        if x_t.ndim != 4 or x_t.shape[0] < 1 or x_t.shape[1] != 64:
            raise ValueError("Qwen21 forward requires nonempty BCHW with 64 unpatched latent channels.")
        if any(size < 2 or size % 2 for size in x_t.shape[-2:]):
            raise ValueError("Native Qwen21 image-slot masks require positive even latent height and width.")
        if t.ndim != 1 or t.shape[0] != x_t.shape[0]:
            raise ValueError("Qwen21 timestep must contain one value per batch example.")
        primary, extra = unpack_condition_container(condition)
        embeds, text_mask = primary
        image_mask = extra.pop("image_pad_mask")
        # Shared batch movement may cast cached boolean leaves to model dtype.
        # Restore binary mask semantics at the native boundary, never treating
        # arbitrary floating attention weights as an image-slot mask.
        if not torch.all((image_mask == 0) | (image_mask == 1)):
            raise ValueError("Native Qwen21 image-slot masks must be binary.")
        image_mask = image_mask.bool()
        if text_mask is not None:
            if not torch.all((text_mask == 0) | (text_mask == 1)):
                raise ValueError("Native Qwen21 text masks must be binary.")
            text_mask = text_mask.bool()
        sources = extra.pop("source_latents", ())
        if extra:
            raise ValueError(f"Unknown Qwen21 condition fields: {sorted(extra)}")
        if not isinstance(sources, (tuple, list)):
            raise TypeError("source_latents must be a tuple of BCHW tensors, one per source image.")
        if embeds.ndim != 3 or embeds.shape[0] != x_t.shape[0] or embeds.shape[1] == 0:
            raise ValueError("Native VLM embeddings must align with the nonempty target batch.")
        if image_mask.shape != embeds.shape[:2] or image_mask.shape[0] != x_t.shape[0]:
            raise ValueError("Native image-slot masks must align with every VLM embedding.")
        if text_mask is not None:
            if text_mask.shape != embeds.shape[:2]:
                raise ValueError("Native text masks must align with every VLM embedding.")
            if torch.any(image_mask & ~text_mask):
                raise ValueError("Native image slots cannot be masked as text padding.")
        if not torch.equal(image_mask, image_mask[:1].expand_as(image_mask)):
            raise ValueError("Native Qwen21 batches require a shared image-slot layout.")
        for source in sources:
            if source.ndim != 4 or source.shape[:2] != x_t.shape[:2]:
                raise ValueError("Every source latent must match the target BCHW batch and 64-channel width.")
            if any(size < 2 or size % 2 for size in source.shape[-2:]):
                raise ValueError("Native source latent geometry must be positive and even.")
        source_tokens = sum(source.shape[-2] * source.shape[-1] for source in sources)
        if int(image_mask[0].sum()) * 4 != source_tokens:
            raise ValueError("Every source latent must occupy exactly its native VLM image slots.")
        packed = [self._pack_latents(source) for source in sources]
        shapes = [(1, source.shape[-2], source.shape[-1]) for source in sources]
        packed.append(self._pack_latents(x_t))
        shapes.append((1, x_t.shape[-2], x_t.shape[-1]))
        slots = image_mask.new_ones(x_t.shape[0], x_t.shape[-2] * x_t.shape[-1] // 4)
        return dict(
            hidden_states=torch.cat(packed, dim=1),
            timestep=t.to(x_t.dtype),
            encoder_hidden_states=embeds,
            encoder_hidden_states_mask=text_mask,
            img_shapes=[shapes for _ in range(x_t.shape[0])],
            img_mask=torch.cat([image_mask, slots], dim=1),
            return_dict=False,
        )

    def forward(
        self, x_t, t, condition=None, r=None, fwd_pred_type=None,
        return_logvar=False, return_features_early=False, feature_indices=None, **kwargs,
    ):
        if return_logvar or return_features_early or feature_indices:
            raise NotImplementedError("Qwen21 uses scoped Pivot hooks, not classify_forward/logvar.")
        if kwargs:
            raise TypeError(f"Unexpected Qwen21 forward arguments: {sorted(kwargs)}")
        inputs = self.native_inputs(x_t, t, condition)
        # Caches are deliberately absent during training: prefix features must remain live.
        output = self.transformer(**inputs)[0][:, -x_t.shape[-2] * x_t.shape[-1]:]
        output = self._unpack_latents(output, *x_t.shape[-2:])
        return self.noise_scheduler.convert_model_output(
            x_t, output, t, src_pred_type=self.net_pred_type,
            target_pred_type=fwd_pred_type or self.net_pred_type,
        )

    def init_preprocessors(self):
        if not hasattr(self, "conditioning"):
            from .conditioning import QwenImage21Conditioning, QwenImage21VAE

            pipeline = native_pipeline_class().from_pretrained(
                self.model_id, revision=self.model_revision, transformer=self.transformer,
                cache_dir=self.cache_dir, local_files_only=self.local_files_only,
                torch_dtype=torch.bfloat16,
            )
            pipeline.text_encoder.eval().requires_grad_(False)
            pipeline.vae.eval().requires_grad_(False)
            self.conditioning = QwenImage21Conditioning(pipeline)
            self.text_encoder = self.conditioning
            self.vae = QwenImage21VAE(pipeline)

    def init_text_encoder(self, torch_dtype=torch.bfloat16):
        self.init_preprocessors()

    def init_vae(self):
        self.init_preprocessors()

    def to(self, *args, **kwargs):
        time_embedding = getattr(self.transformer, "time_text_embed", None)
        time_projection = getattr(time_embedding, "time_proj", None)
        frequencies = getattr(time_projection, "freqs", None)
        if frequencies is not None and frequencies.dtype != torch.float32:
            raise ValueError("Native Qwen21 timestep frequencies were already rounded; reload the native model.")
        super().to(*args, **kwargs)
        if frequencies is not None:
            # Keep the original FP32 values, never promote the rounded buffer.
            time_projection.freqs = frequencies.to(
                device=time_projection.freqs.device, dtype=torch.float32
            )
        return self

    def fully_shard(self, **kwargs):
        from torch.distributed.fsdp import fully_shard

        if self.transformer.gradient_checkpointing:
            self.transformer.disable_gradient_checkpointing()
            blocks = tuple(type(block) for block in self.transformer.transformer_blocks)
            apply_fsdp_checkpointing(self.transformer, check_fn=lambda block: isinstance(block, blocks))
        for block in self.transformer.transformer_blocks:
            fully_shard(block, **kwargs)
        fully_shard(self.transformer, **kwargs)

    def reset_parameters(self):
        from diffusers.models.normalization import RMSNorm

        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                module.reset_parameters()
            elif type(module).__name__ == "QwenImage21ZeroCenterRMSNorm":
                torch.nn.init.zeros_(module.weight)
            elif isinstance(module, RMSNorm):
                if module.weight is not None:
                    torch.nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    torch.nn.init.zeros_(module.bias)
        # Native RoPE tables are plain attributes, not registered buffers.
        rope = self.transformer.pos_embed
        with torch.device("cpu"):
            replacement = type(rope)(theta=rope.theta, axes_dim=rope.axes_dim)
        rope.freqs = replacement.freqs
        time_projection = self.transformer.time_text_embed.time_proj
        device = time_projection.freqs.device
        with torch.device("cpu"):
            replacement_time = type(time_projection)(
                timestep_dim=time_projection.timestep_dim, time_factor=time_projection.time_factor
            )
        time_projection.freqs = replacement_time.freqs.to(device=device, dtype=torch.float32)
        SMDNetwork.reset_parameters(self)

    @staticmethod
    def rescale_cfg_velocity(conditional, combined):
        return combined

    def get_native_reference_scheduler_snapshot(self):
        """Reference provenance, distinct from the distilled SMD sampling protocol."""
        return {
            "model_revision": self.model_revision,
            "type": "FlowMatchEulerDiscreteScheduler",
            "base_shift": 0.5, "max_shift": 0.9,
            "base_image_seq_len": 256, "max_image_seq_len": 8192,
            "time_shift_type": "exponential", "shift_terminal": 0.02,
            "native_default_steps": 40,
            "training_policy": "SMD RF query/segment grid; not the native 40-step terminal-stretched grid.",
            "teacher": "Native denoiser evaluated at SMD-provided normalized sigma; no teacher-output modification.",
        }

    @torch.no_grad()
    def sample(
        self, noise, condition=None, neg_condition=None, guidance_scale=1.0,
        num_steps=40, callback_on_step_end=None, **kwargs,
    ):
        import copy
        import numpy as np

        if kwargs:
            raise TypeError(f"Unexpected Qwen21 sampler arguments: {sorted(kwargs)}")
        if not hasattr(self, "conditioning"):
            raise RuntimeError("Initialize native preprocessors or attach conditioning before sampling.")
        scheduler = copy.deepcopy(self.conditioning.pipeline.scheduler)
        cfg = scheduler.config
        seq_len = noise.shape[-2] * noise.shape[-1]
        mu = cfg.base_shift + (cfg.max_shift - cfg.base_shift) * (
            seq_len - cfg.base_image_seq_len
        ) / (cfg.max_image_seq_len - cfg.base_image_seq_len)
        scheduler.set_timesteps(
            sigmas=np.linspace(1.0, 1.0 / num_steps, num_steps), device=noise.device, mu=mu
        )
        latents = noise
        for index, timestep in enumerate(scheduler.timesteps):
            t = timestep.expand(noise.shape[0]).to(noise.dtype) / 1000
            pred = self(latents, t, condition, fwd_pred_type="flow")
            if guidance_scale > 1 and neg_condition is not None:
                negative = self(latents, t, neg_condition, fwd_pred_type="flow")
                pred = negative + guidance_scale * (pred - negative)
            latents = scheduler.step(pred, timestep, latents, return_dict=False)[0]
            if callback_on_step_end is not None:
                callback_on_step_end(index, timestep, latents)
        return latents
