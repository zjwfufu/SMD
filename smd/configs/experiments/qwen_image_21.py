# SPDX-License-Identifier: Apache-2.0
"""Joint Qwen21 distillation using SMD's RF segment grid.

The native reference scheduler has shift_terminal=0.02. That inference-only
terminal stretch is not silently injected into SMD's training/query schedule.
Teachers retain the native forward at the normalized sigma provided by SMD.
"""

from smd.configs.experiments.qwen_image import create_config as create_parent_config
from smd.utils import LazyCall as L


def create_config():
    config = create_parent_config()
    target = "smd.networks.QwenImage21.network.QwenImage21"
    config.model.net = L(target)(
        use_lora=True, lora_rank=256, lora_alpha=256, conditioning_resolution=1024
    )
    config.model.teacher = L(target)(use_lora=False, conditioning_resolution=1024)
    # The exact two-rank reverse-tied gradient gate has not passed.
    config.model.tie_backbone = False
    config.model.add_teacher_to_fsdp_dict = False
    config.model.input_shape = [64, 64, 64]
    config.model.guidance_scale = 1.0
    config.model.teacher_cfg_scale = 1.0
    config.model.teacher_repulsion_cfg_scale = 1.0
    config.model.cfg_norm_rescale = False
    # A paired identical CFG=1 teacher has no useful repulsion baseline.
    config.model.teacher_repulsion_weight = 0.0
    config.model.dynamic_shift_max_shift = 0.9
    config.model.dynamic_shift_max_seq_len = 8192
    config.model.sample_t_cfg.shift = 1.0
    config.dataloader_train = L("smd.datasets.qwen_image_21.QwenImage21JointLoader")(
        t2i_manifest="assets/qwen_image_21/t2i.ready.jsonl",
        edit_manifest="assets/qwen_image_21/edit.ready.jsonl",
        approval_manifest="assets/qwen_image_21/training_approval.json",
        batch_size=1, sampler_start_idx=None, alpha_interleave=True,
    )
    config.log_config.name = "qwen_image_21"
    # Never reuse an old Qwen preview condition cache for a new VLM/alpha VAE.
    # Main can re-enable previews after wiring a versioned native Qwen21 cache.
    config.trainer.callbacks.pop("samples", None)
    config.trainer.callbacks.pop("prompt_samples", None)
    return config
