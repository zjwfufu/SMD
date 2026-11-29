# SPDX-License-Identifier: Apache-2.0
"""Add the dependency-only MOSS runtime to an already fused student package."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smd.networks.MOSSImage.turbo import validate_metadata


def package(weights):
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((weights / "sampling.json").read_text())
    validate_metadata(metadata)
    index = json.loads((weights / "diffusion_pytorch_model.safetensors.index.json").read_text())
    if not (weights / "config.json").is_file():
        raise FileNotFoundError("Missing native denoiser config.json.")
    checksums = json.loads((weights / "sha256.json").read_text())
    for filename in set(index["weight_map"].values()):
        if Path(filename).name != filename:
            raise ValueError("Invalid weight shard filename.")
        with (weights / filename).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksums.get(filename) != digest:
            raise ValueError(f"Weight checksum mismatch: {filename}")
    runtime = root / "smd/networks/MOSSImage"
    files = {
        "moss_image/__init__.py": (runtime / "__init__.py").read_bytes(),
        "moss_image/pipeline_moss_image.py": (runtime / "pipeline_moss_image.py").read_bytes(),
        "moss_image/turbo.py": (runtime / "turbo.py").read_bytes(),
        "LICENSE": (root / "licenses/MOSS-Image/LICENSE").read_bytes(),
        "NOTICE": (
            b"Includes the Apache-2.0 MOSS-Image standalone transformer and pipeline.\n"
            b"Upstream: https://github.com/OpenMOSS/MOSS-Image\n"
            b"Source: OpenMOSS-Team/MOSS-Image-SFT, revision\n"
            b"f972bd4b4b9e3852133cc5da954d87bc32cd8fb9.\n"
            b"Text encoders and VAE are loaded from the pinned base and are not redistributed here.\n"
        ),
        "requirements.txt": (
            b"torch==2.7.1\ndiffusers==0.38.0\ntransformers==5.17.0\n"
            b"accelerate==1.15.0\nsafetensors==0.9.0rc0\nPillow==11.3.0\n"
        ),
    }
    for relative, content in files.items():
        target = weights / relative
        if target.exists() and target.read_bytes() != content:
            raise FileExistsError(f"Preserve conflicting package file before retrying: {target}")
    for relative, content in files.items():
        target = weights / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        checksums[relative] = hashlib.sha256(content).hexdigest()
    for relative in ("config.json", "sampling.json", "diffusion_pytorch_model.safetensors.index.json"):
        checksums[relative] = hashlib.sha256((weights / relative).read_bytes()).hexdigest()
    (weights / "sha256.json").write_text(json.dumps(checksums, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    package(args.weights)
    print("Verified weights and installed standalone MOSS runtime.")


if __name__ == "__main__":
    main()
