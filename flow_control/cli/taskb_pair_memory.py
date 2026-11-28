"""Replay signed two-port responses on the native solver time grid."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from flow_control.cli.taskb_spatial24 import schedule
from flow_control.rom.taskb_pair_memory import encode
from flow_control.rom.taskb_spatial_refine import LocalMemoryROM
from flow_control.rom.taskb_ssnn_data import FORCES, sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "schedule", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--head", choices=("additive", "taper", "wave", "rms", "odd", "signed"))
    args = parser.parse_args(argv)
    lock = json.loads((args.model / "lock.json").read_text())
    for name, digest in lock["files"].items():
        if sha256(args.model / name) != digest:
            raise ValueError(f"模型指纹不符 {name}")
    torch.set_num_threads(1)
    anchor = LocalMemoryROM.load(args.model / "anchor.pt")
    t, u = schedule(args.schedule)
    contrast = "signed.npy" in lock["files"]
    head = args.head or ("signed" if contrast else "rms")
    if contrast != (head in ("odd", "signed")):
        parser.error("所选分支与模型包不匹配")
    if contrast:
        from flow_control.rom.taskb_pair_contrast import predict
        weights = np.load(args.model / (head + ".npy"), allow_pickle=False)
        curve = predict(anchor, u, weights, head == "signed")
    else:
        base, taper, x = encode(anchor, u)
        if head in ("rms", "wave"):
            curve = taper + x @ np.load(args.model / (head + ".npy"), allow_pickle=False)
        else:
            curve = base if head == "additive" else taper
    with args.out.open("x") as stream:
        np.savetxt(stream, np.column_stack((t, curve)), delimiter=",", comments="",
                   header=",".join(("physical_time", *("delta_" + z for z in FORCES))))
    return 0
