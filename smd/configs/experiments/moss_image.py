# SPDX-License-Identifier: Apache-2.0
"""Eight-step MOSS-Image-SFT distillation with native numerical conventions."""

from smd.configs.defaults import create_base_config
from smd.configs.distillation import configure_callbacks
from smd.utils import LazyCall as L


def create_config():
    config = create_base_config("moss_image")
    config.model.net = L("smd.networks.MOSSImage.network.MOSSImage")(
        model_id="OpenMOSS-Team/MOSS-Image-SFT",
        model_revision="f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
        use_lora=True, lora_rank=128, lora_alpha=128, lora_dropout=0.0,
    )
    config.model.teacher = L("smd.networks.MOSSImage.network.MOSSImage")(
        model_id="OpenMOSS-Team/MOSS-Image-SFT",
        model_revision="f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
        use_lora=False, disable_grad_ckpt=True,
    )
    # State, noise, CFG and Euler updates stay FP32, while the native network
    # and Pivot own their BF16 compute/FSDP policy and the decoder stays FP32.
    config.model.precision = "float32"
    config.model.precision_amp = None
    config.model.precision_amp_infer = None
    config.model.precision_amp_enc = None
    config.model.precision_fsdp = "bfloat16"
    config.model.student_sample_steps = 8
    config.model.final_step_size_scale = 1.0
    config.model.input_shape = [128, 64, 64]
    config.model.sample_t_cfg.shift = 5.0
    config.model.sample_t_cfg.min_t = 0.0
    config.model.sample_t_cfg.max_t = 1.0
    config.model.guidance_scale = 3.0
    config.model.teacher_cfg_scale = 3.0
    config.model.skip_layers = [22]
    config.model.teacher_repulsion_weight = 0.2
    config.model.teacher_repulsion_cfg_scale = 1.0
    config.model.pivot_num_query_points = 4
    config.model.query_seed = 0
    config.model.add_teacher_to_fsdp_dict = False
    config.model.backbone_unfreeze_allowlist = ["final_norm_video"]
    config.model.net_optimizer.lr = 5e-5
    config.model.pivot_optimizer.lr = 5e-5
    config.dataloader_train = L("smd.datasets.prompt_only.PromptOnlyLoader")(
        dataset_path="data/moss_image_enhanced/train",
        prompt_key="moss_prompt", batch_size=1, sampler_start_idx=None, num_workers=0, seed=0, shuffle=True,
    )
    config.trainer.tf32_enabled = False
    return configure_callbacks(config)
