# SPDX-License-Identifier: Apache-2.0
"""Build MOSS fixed conditions without invalidating other families' cache signatures."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from smd.callbacks.sampling.engine import copy_tree
from smd.callbacks.sampling.inputs.cache import ROOT, cache_path, read_cache, signature, write_cache
from smd.configs.callbacks import fixed_preview_source
from smd.configs.experiments.moss_image import create_config
from smd.networks.MOSSImage.network import MOSSImageTextEncoder
from smd.trainer import Trainer
from tools.cache_prompt_samples import raw_cases


def build(device="cuda:0", force=False):
    config = create_config()
    source = fixed_preview_source(config)
    expected = signature(config, source)
    path = ROOT / cache_path(config)
    if path.exists() and not force:
        return read_cache(path, expected_signature=expected)
    encoder = MOSSImageTextEncoder(config.model.net.model_id, config.model.net.model_revision).to(device=device)
    model = SimpleNamespace(
        net=SimpleNamespace(network_family="moss_image", text_encoder=encoder),
        config=config.model, device=torch.device(device), precision=torch.float32,
        precision_amp_enc=None, input_shape=config.model.input_shape,
    )
    trainer = Trainer.__new__(Trainer)
    cases = [
        copy_tree(trainer.preprocess_data(model, raw), "cpu")
        for raw in raw_cases(config, source, "moss_image")
    ]
    return write_cache(
        path, cases, cache_signature=expected, source=source,
        model_source=f"{config.model.net.model_id}@{config.model.net.model_revision}",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    import os

    os.chdir(ROOT)
    manifest, _ = build(args.device, args.force)
    print(f"Verified {len(manifest['records'])} fixed MOSS conditions.")


if __name__ == "__main__":
    main()
