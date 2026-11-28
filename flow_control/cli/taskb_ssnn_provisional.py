"""复现 Task B trial06 的临时 SS-NN 试训，输出到独立目录。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from flow_control.cli.taskb_ssnn import (
    FLAGS, bind_participation, load_weights, record_metrics, reserve_output, source_fingerprints, write_json,
)
from flow_control.rom import taskb_ssnn as models
from flow_control.rom import taskb_ssnn_data as data

SIZE, SEED, EPOCHS = 16, 17, 24


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    out = reserve_output(args.output_dir, parser)
    dt = data.SOLVER_DT
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    code = source_fingerprints()
    runner_sha = data.sha256(Path(__file__))
    cases, reference, fingerprints = data.load_released_dataset(args.data_dir.resolve(), dt, provisional=True)
    train = [case for case in cases if case.split == "train" and case.mask.any()]
    development = [case for case in cases if case.split == "dev" and case.mask.any()]
    if not train or not development:
        raise ValueError("训练和开发集都需要有可评分的工况")
    bind_participation(fingerprints, train, development)
    ratio = dt / data.DT
    retention, gain, flow = models.fit_flow(train, ratio)
    train_flow = [models.predict_flow(case.commands, retention, gain) for case in train]
    x_scale = models.balanced_rms([x[c.mask] for x, c in zip(train_flow, train, strict=True)], 0.05)
    y_scale = models.balanced_rms([c.delta[c.mask] for c in train], 1.0)
    metadata = {"dt_s": dt, "input_scale_kg_s": x_scale.tolist(), "output_scale_n": y_scale.tolist(),
                "flow_retention": retention.tolist(), "flow_gain": gain.tolist()}
    write_json(out / "preprocessing.json", metadata)
    write_json(out / "flow_fit.json", dict(zip(data.COMMANDS, flow, strict=True)))
    weights, trial = models.fit_ssnn(
        [x / x_scale for x in train_flow], [c.delta / y_scale for c in train],
        [models.predict_flow(c.commands, retention, gain) / x_scale for c in development],
        [c.delta / y_scale for c in development],
        train_masks=[c.mask for c in train], dev_masks=[c.mask for c in development],
        size=SIZE, seed=SEED, epochs=EPOCHS, dt_ratio=ratio,
    )
    path = out / "ssnn_state16_seed17.pt"
    torch.save(weights, path)
    selected = load_weights("ssnn", path, SIZE, dt)
    summary = record_metrics(out, {"ssnn": selected}, metadata, development)
    status = "PROVISIONAL_TRAIN_DEV"
    write_json(out / "development_summary.json", {
        "status": status, "train_cases": len(train), "development_cases": len(development),
        "train_scored_steps": sum(int(c.mask.sum()) for c in train),
        "development_scored_steps": sum(int(c.mask.sum()) for c in development),
        "models": summary, "trial": trial, "wall_time_s": time.monotonic() - started, **FLAGS,
    })
    data.write_csv(out / "off_reference.csv", ("physical_time", *data.FORCES),
                   np.column_stack((data.model_times(len(reference), dt), reference)))
    locked = (path.name, "off_reference.csv", "preprocessing.json", "development_summary.json",
              "development_metrics.csv", "flow_fit.json")
    if source_fingerprints() != code or data.sha256(Path(__file__)) != runner_sha:
        raise ValueError("训练期间源代码指纹发生变化，无法冻结本次权重")
    write_json(out / "freeze_manifest.json", {
        "schema": "taskB_ssnn_freeze_v1", "status": status, "dataset": fingerprints,
        "code": code, "runner_sha256": runner_sha, "threads": torch.get_num_threads(), "cpu_only": True,
        "models": {"ssnn": path.name}, "state_size": SIZE, "seed": SEED,
        "contract": {"dt_s": dt, "start_s": data.START},
        "files": {name: data.sha256(out / name) for name in locked}, **FLAGS,
    })
    return 0
