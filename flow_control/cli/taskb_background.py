"""Estimate six unforced background loads from a strictly past-only initialization window."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from flow_control.cli.taskb_spatial24 import FLAGS, save, table
from flow_control.rom.taskb_ssnn_data import FORCES, sha256

PAST = 100
FUTURE = 400
COMPONENTS = 24
SEED = 29
TRAIN_FIRST = 601
TRAIN_LAST = 2600
TEST_STARTS = (2900, 3300, 3700, 4100, 4500)
WINDOWS = ((0, 10), (10, 25), (25, 50), (50, 100), (100, 200), (200, 400), (0, 400))
METHODS = ("mean", "persistence", "ridge", "neural")


def load_samples(data_dir: Path, ticks: set[int]) -> dict[int, np.ndarray]:
    """Read the requested physical millisecond right endpoints from the certified native CSV."""
    contract = json.loads((data_dir / "data_contract.json").read_text())
    path = data_dir / contract["reference_file"]
    if (tuple(contract["output_columns"]) != FORCES or contract["native_dt_s"] != .0001
            or contract["reference"] != "taskB_reference_long" or sha256(path) != contract["reference_sha256"]):
        raise ValueError("全关参考的物理合同或指纹不符")
    selected = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            t = float(row["physical_time"]) * 1000
            k = round(t)
            if k in ticks and abs(t - k) < 1e-6:
                if k in selected:
                    raise ValueError("全关参考的时间端点重复")
                selected[k] = np.asarray([float(row[c]) for c in FORCES])
    if set(selected) != ticks or not all(np.isfinite(v).all() for v in selected.values()):
        raise ValueError("无控参考缺少所需的物理毫秒端点或包含非有限力值")
    return selected


def window(samples, end, duration):
    return np.stack([samples[k] for k in range(end - duration + 1, end + 1)])


def projection(rows):
    mean = rows.mean(axis=0)
    centered = rows - mean
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    axes = axes[:COMPONENTS]
    scales = np.maximum(singular[:COMPONENTS] / np.sqrt(len(rows)), 1e-8)
    return mean, axes, scales


def encode(rows, mean, axes, scales):
    return ((rows - mean) @ axes.T) / scales


def new_head():
    return nn.Sequential(nn.Linear(COMPONENTS, 32), nn.Tanh(), nn.Linear(32, COMPONENTS))


def fit_model(samples):
    start = np.arange(TRAIN_FIRST + PAST - 1, TRAIN_LAST - FUTURE + 1, 2)
    train_values = window(samples, TRAIN_LAST, TRAIN_LAST - TRAIN_FIRST + 1)
    offset = train_values.mean(0)
    scale = np.maximum(train_values.std(0), 1e-8)
    histories = np.stack([(window(samples, t, PAST) - offset) / scale for t in start])
    futures = np.stack([(window(samples, t + FUTURE, FUTURE) - offset) / scale for t in start])
    x = histories.reshape(len(start), -1)
    y = futures.reshape(len(start), -1)
    xm, xa, xs = projection(x)
    ym, ya, ys = projection(y)
    inputs = encode(x, xm, xa, xs)
    outputs = encode(y, ym, ya, ys)
    gram = inputs.T @ inputs / len(inputs)
    weights = np.linalg.solve(gram + .1 * np.eye(COMPONENTS), inputs.T @ outputs / len(inputs))
    torch.manual_seed(SEED)
    net = new_head()
    opt = torch.optim.AdamW(net.parameters(), lr=.008, weight_decay=.005)
    inputs_t, outputs_t = (torch.as_tensor(a, dtype=torch.float32) for a in (inputs, outputs))
    for _ in range(180):
        loss = (net(inputs_t) - outputs_t).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    spec = dict(offset=offset, scale=scale, xm=xm, xa=xa, xs=xs, ym=ym, ya=ya, ys=ys, ridge=weights)
    return spec, net.eval(), start


@torch.inference_mode()
def forecast(history, spec, net):
    history = np.asarray(history, dtype=float)
    if history.shape != (PAST, len(FORCES)) or not np.isfinite(history).all():
        raise ValueError("需要截至启动时刻的 100 个 1 ms 六区力样本")
    scaled = (history - spec["offset"]) / spec["scale"]
    x = encode(scaled.reshape(1, -1), spec["xm"], spec["xa"], spec["xs"])
    latent = {"ridge": x @ spec["ridge"], "neural": net(torch.as_tensor(x, dtype=torch.float32)).double().numpy()}
    curves = dict(mean=np.broadcast_to(spec["offset"], (FUTURE, 6)).copy(),
                  persistence=np.broadcast_to(history[-1], (FUTURE, 6)).copy())
    for name, scores in latent.items():
        flat = (scores * spec["ys"]) @ spec["ya"] + spec["ym"]
        curves[name] = flat.reshape(FUTURE, 6) * spec["scale"] + spec["offset"]
    return curves


def fit(data_dir, out, registration=None):
    out.mkdir(parents=True, exist_ok=False)
    fit_ticks = set(range(TRAIN_FIRST, TRAIN_LAST + 1))
    spec, model, starts = fit_model(load_samples(data_dir, fit_ticks))
    np.savez(out / "projections.npz", **spec)
    torch.save(model.state_dict(), out / "neural.pt")
    head = new_head().eval()
    head.load_state_dict(torch.load(out / "neural.pt", weights_only=True, map_location="cpu"))
    predictions = {}
    histories = {t for o in TEST_STARTS for t in range(o - PAST + 1, o + 1)}
    if histories.intersection(fit_ticks):
        raise ValueError("测试历史与拟合时间段重叠")
    obs = load_samples(data_dir, histories)
    with np.load(out / "projections.npz", allow_pickle=False) as frozen:
        for origin in TEST_STARTS:
            history = window(obs, origin, PAST)
            curves = forecast(history, spec, model)
            replay = forecast(history, frozen, head)
            for name in METHODS:
                np.testing.assert_array_equal(replay[name], curves[name])
            path = out / f"from_{origin}ms.npz"
            np.savez_compressed(path, history=history, **curves)
            predictions[origin] = sha256(path)
    save(out / "prediction_lock.json", dict(time_utc=datetime.now(timezone.utc).isoformat(), forecast_times_ms=list(TEST_STARTS),
         fit_first_ms=TRAIN_FIRST, fit_last_ms=TRAIN_LAST, train_origins=len(starts), dt_s=.001,
         history_samples=PAST, horizon=FUTURE, output_order=FORCES, components=COMPONENTS, seed=SEED,
         source_sha256=sha256(Path(__file__)), registration_sha256=sha256(registration) if registration else None,
         reference_sha256=sha256(data_dir / "reference_fz.csv"), projections_sha256=sha256(out / "projections.npz"),
         weights_sha256=sha256(out / "neural.pt"), predictions=predictions, **FLAGS))


def score(data_dir, out):
    lock = json.loads((out / "prediction_lock.json").read_text())
    if (lock["source_sha256"] != sha256(Path(__file__)) or lock["reference_sha256"] != sha256(data_dir / "reference_fz.csv")
            or tuple(lock["forecast_times_ms"]) != TEST_STARTS
            or lock["projections_sha256"] != sha256(out / "projections.npz") or lock["weights_sha256"] != sha256(out / "neural.pt")):
        raise ValueError("背景预测与冻结合同不符")
    truth_ticks = {t for origin in TEST_STARTS for t in range(origin + 1, origin + FUTURE + 1)}
    if len(truth_ticks) != FUTURE * len(TEST_STARTS) or min(truth_ticks) <= TRAIN_LAST:
        raise ValueError("计分块与训练段或其他计分块重叠")
    observed = load_samples(data_dir, truth_ticks)
    rows = []
    for origin in TEST_STARTS:
        actual = window(observed, origin + FUTURE, FUTURE)
        packet = out / f"from_{origin}ms.npz"
        if sha256(packet) != lock["predictions"][str(origin)]:
            raise ValueError(f"预测内容已变更 {origin}")
        with np.load(packet, allow_pickle=False) as frozen:
            for low, high in WINDOWS:
                y = actual[low:high]
                for name in METHODS:
                    pred = frozen[name][low:high]
                    err = pred - y
                    zone = np.sqrt(np.mean(err**2, axis=0))
                    rows.append(dict(start_ms=origin, first_lead_ms=low+1, last_lead_ms=high, method=name,
                                     wave_rmse_N=float(zone.mean()), sum_wave_rmse_N=float(np.sqrt(np.mean(err.sum(1)**2))),
                                     sum_rms_mae_N=float(abs(pred.sum(1).std()-y.sum(1).std())), **dict(zip(FORCES,zone.tolist()))))
    table(out / "per_block.csv", rows)
    summary = []
    for low, high in WINDOWS:
        for name in METHODS:
            selected = [r for r in rows if (r["first_lead_ms"], r["last_lead_ms"], r["method"]) == (low+1, high, name)]
            summary.append(dict(first_lead_ms=low+1, last_lead_ms=high, method=name, blocks=len(selected),
                                **{k: float(np.mean([r[k] for r in selected])) for k in ("wave_rmse_N","sum_wave_rmse_N","sum_rms_mae_N",*FORCES)}))
    table(out / "summary.csv", summary)
    save(out / "scoring_complete.json", dict(time_utc=datetime.now(timezone.utc).isoformat(), lock=sha256(out / "prediction_lock.json"),
         scores=sha256(out / "per_block.csv"), summary=sha256(out / "summary.csv"), **FLAGS))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="stage", required=True)
    training = steps.add_parser("fit")
    training.add_argument("--registration", type=Path)
    scoring = steps.add_parser("score")
    for step in (training, scoring):
        step.add_argument("--data", type=Path, required=True)
        step.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.stage == "fit":
        fit(args.data, args.out, args.registration)
    else:
        score(args.data, args.out)
    return 0
