#!/usr/bin/env python3
"""Set up RoNIN for GraphWalker: the code (cloned) and a pretrained model (installed).

GraphWalker runs RoNIN through the ronin_for_sensorlogger fork (GPL-3.0). This script

  1. clones the fork into GRAPHWALKER_RONIN (default third_party/ronin_for_sensorlogger)
     at the commit GraphWalker was tested with, if it is not there yet;
  2. installs the pretrained model: the RoNIN authors distribute their models through
     FRDR (https://doi.org/10.20383/102.0543, downloaded with Globus, under their own
     licence for non-commercial research), so it cannot be fetched automatically.
     Download ronin_resnet/checkpoint_gsn_latest.pt yourself and pass it with
     --checkpoint; it is copied into place;
  3. checks that the model loads.

    python setup_ronin.py                                   # clone + check
    python setup_ronin.py --checkpoint ~/Downloads/ronin_resnet/checkpoint_gsn_latest.pt
"""
import argparse
import os
import shutil
import subprocess
import sys

from graphwalker import paths

REPO_URL = "https://github.com/scilari/ronin_for_sensorlogger"
TESTED_COMMIT = "5f093edabb0084b8f3cce3fcad168fa08cac7945"
MODEL_SOURCE = "https://doi.org/10.20383/102.0543"


def clone(repo_url, target):
    if os.path.isfile(os.path.join(target, "source", "model_resnet1d.py")):
        print(f"RoNIN code: found at {target}")
        return True
    if os.path.exists(target) and os.listdir(target):
        print(f"RoNIN code: {target} exists but has no source/model_resnet1d.py; "
              "remove it or point GRAPHWALKER_RONIN elsewhere.")
        return False
    print(f"RoNIN code: cloning {repo_url} into {target}")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    try:
        subprocess.run(["git", "clone", "--quiet", repo_url, target], check=True)
        subprocess.run(["git", "-C", target, "checkout", "--quiet", TESTED_COMMIT], check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"RoNIN code: clone failed ({e}). Clone {repo_url} into {target} by hand.")
        return False
    return True


def install_checkpoint(src, dst):
    src = os.path.abspath(os.path.expanduser(src))
    if not os.path.isfile(src):
        print(f"Model: {src} not found.")
        return False
    if os.path.abspath(dst) != src:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        print(f"Model: copied {src} -> {dst}")
    return True


def check_model(path):
    """Load the checkpoint into the network GraphWalker uses."""
    try:
        import torch
        from graphwalker.graph_walker_online import _build_resnet18
        net = _build_resnet18(200)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["model_state_dict"])
    except Exception as e:  # report any failure in plain words
        print(f"Model: {path} does not load ({type(e).__name__}: {e}).")
        return False
    print(f"Model: {path} loads.")
    return True


def main():
    ap = argparse.ArgumentParser(description="Set up RoNIN for GraphWalker.")
    ap.add_argument("--checkpoint", help="downloaded ronin_resnet/checkpoint_gsn_latest.pt to install")
    ap.add_argument("--repo-url", default=REPO_URL, help="fork to clone (default: %(default)s)")
    a = ap.parse_args()

    if not clone(a.repo_url, paths.RONIN_DIR):
        sys.exit(1)
    if a.checkpoint and not install_checkpoint(a.checkpoint, paths.RONIN_CHECKPOINT):
        sys.exit(1)
    if not os.path.isfile(paths.RONIN_CHECKPOINT):
        print("Model: missing. Download the RoNIN pretrained models from\n"
              f"  {MODEL_SOURCE}\n"
              "(Globus; licensed by the RoNIN authors for non-commercial research), then run\n"
              "  python setup_ronin.py --checkpoint <path>/ronin_resnet/checkpoint_gsn_latest.pt")
        sys.exit(1)
    if not check_model(paths.RONIN_CHECKPOINT):
        sys.exit(1)
    print("RoNIN is ready.")


if __name__ == "__main__":
    main()
