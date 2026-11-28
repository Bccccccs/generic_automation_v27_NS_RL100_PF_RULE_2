"""Fit a command-history correction while preserving the parent model and held-out split."""
import argparse
import copy
import shutil
from pathlib import Path

import numpy as np
import torch

from flow_control.cli.taskb_ssnn import (
    FLAGS, ROOT, bind_participation, load_weights, record_metrics, reserve_output, source_fingerprints, write_json,
)
from flow_control.rom import taskb_ssnn as models, taskb_ssnn_data as data
from flow_control.rom.taskb_ssnn_memory import MemorySSNN, response_states
from flow_control.taskb_ssnn_data import validate_split_manifest
import json


def cache_cases(cases, parent, meta, ref):
    items = []
    for c in cases:
        x = models.predict_flow(c.commands, np.array(meta["flow_retention"]), np.array(meta["flow_gain"]))
        x = x / meta["input_scale_kg_s"]
        with torch.no_grad():
            base = parent.rollout(torch.tensor(x[None], dtype=torch.float32))[0][0]
        items.append(dict(case=c, base=base, x=torch.from_numpy(response_states(x, meta["dt_s"])),
                          y=torch.tensor(c.delta / meta["output_scale_n"], dtype=torch.float32),
                          ref=torch.tensor(ref[:len(x)].sum(axis=1), dtype=torch.float32),
                          mask=torch.from_numpy(c.mask)))
    return items


def control_effect(trajectory, reference):
    return torch.stack(((trajectory-reference).mean(), trajectory.std(unbiased=False)-reference.std(unbiased=False)))


@torch.no_grad()
def assess(model, items, scales):
    rows = []
    for item in items:
        prediction = item["base"]
        if model is not None:
            prediction = prediction + model.correction(item["x"])
        pred, truth = prediction * scales, item["y"] * scales
        ref, mask = item["ref"], item["mask"]
        diff = pred - truth
        control = control_effect(ref + pred.sum(1), ref)
        actual = control_effect(ref + truth.sum(1), ref)
        rows.append(dict(case=item["case"].case_id, region_rmse_n=diff.square().mean(0).sqrt().tolist(),
                         masked_n=float(diff[mask].square().mean(0).sqrt().mean()),
                         full_n=float(diff.square().mean(0).sqrt().mean()),
                         mean_error_n=float(abs(control[0]-actual[0])), rms_error_n=float(abs(control[1]-actual[1])),
                         true_change_n=actual.tolist(), predicted_change_n=control.tolist()))
    return rows


def scores(rows):
    return np.mean([[r[k] for k in ("masked_n", "mean_error_n", "rms_error_n")] for r in rows], axis=0)


def fit_candidate(parent, size, width, train, dev, scales, normalizers, out):
    seed = 17
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MemorySSNN(size, 0.1, width)
    model.base.load_state_dict(parent.state_dict())
    model.base.requires_grad_(False)
    opt = torch.optim.AdamW([*model.hidden.parameters(), *model.readout.parameters()], lr=0.002, weight_decay=0.001)
    history = []
    best_score = np.inf
    for epoch in range(1, 101):
        order = rng.permutation(len(train))
        for group in np.array_split(order, 5):
            losses = []
            for i in group:
                item = train[i]
                # Independently jitter one point per stratum across the complete causal trajectory.
                length = len(item["x"])
                ind = ((np.arange(384) + rng.random(384)) * length / 384).astype(int)
                y, ref, mask = item["y"][ind], item["ref"][ind], item["mask"][ind]
                pr = item["base"][ind] + model.correction(item["x"][ind])
                if not mask.any():
                    continue
                wave = (pr[mask]-y[mask]).square().mean()
                actual = control_effect(ref + (y * scales).sum(1), ref)
                pred = control_effect(ref + (pr * scales).sum(1), ref)
                ctrl = ((pred-actual) / normalizers[1:]).square()
                losses.append(0.7 * wave + 0.1 * ctrl[0] + 0.2 * ctrl[1])
            if losses:
                opt.zero_grad()
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        if epoch % 5 == 0:
            dev_scores = scores(assess(model, dev, scales))
            score = float((dev_scores / normalizers.numpy()) @ [0.7, 0.1, 0.2])
            history.append(dict(epoch=epoch, score=score, errors_n=dev_scores.tolist()))
            if score < best_score:
                best_score, best_epoch, weights = score, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(weights)
    torch.save(weights, out / f"memory_width{width}.pt")
    write_json(out / f"history_width{width}.json", history)
    return model, dict(width=width, score=best_score, epoch=best_epoch,
                       parameters=sum(p.numel() for p in model.parameters()),
                       trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data-dir", "split-release", "parent-model", "output-dir"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args(argv)
    out = reserve_output(args.output_dir, parser)
    dt = data.SOLVER_DT
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root, split, parent_dir = [p.resolve() for p in (args.data_dir, args.split_release, args.parent_model)]
    validate_split_manifest(split)
    for filename in ("dataset_manifest.csv", "split_manifest.csv"):
        if data.sha256(root / filename) != data.sha256(split / filename):
            raise ValueError(f"划分元数据不匹配 {filename}")
    cases, ref, fingerprints = data.load_released_dataset(root, dt, provisional=True)
    train = [c for c in cases if c.split == "train" and c.mask.any()]
    dev = [c for c in cases if c.split == "dev" and c.mask.any()]
    bind_participation(fingerprints, train, dev)
    freeze = json.loads((parent_dir / "freeze_manifest.json").read_text())
    if freeze["status"] != "PROVISIONAL_TRAIN_DEV" or freeze["contract"]["dt_s"] != dt:
        raise ValueError("需要原生步长临时父模型")
    for name, h in freeze["dataset"]["inputs"].items():
        if data.sha256(root/name) != h:
            raise ValueError(f"父模型数据不匹配 {name}")
    weight_name = freeze["models"]["ssnn"]
    for name in (weight_name, "off_reference.csv", "preprocessing.json"):
        if data.sha256(parent_dir/name) != freeze["files"][name]:
            raise ValueError(f"父模型文件不匹配 {name}")
    for name in ("off_reference.csv", "preprocessing.json"):
        shutil.copyfile(parent_dir/name, out/name)
    size = freeze["state_size"]
    parent = load_weights("ssnn", parent_dir/weight_name, size, dt)
    meta = json.loads((out/"preprocessing.json").read_text())
    scales = torch.tensor(meta["output_scale_n"], dtype=torch.float32)
    write_json(out/"study_plan.json", dict(widths=[32,96], seed=17, epochs=100, evaluate_every=5,
               baseline="trial06 eligible", selection="minimum 0.7*masked region RMSE + 0.1*mean MAE + 0.2*RMS MAE, each divided by training scale",
               figure_case="taskB_single_J03_q2p86_w0p1", split_sha256=data.sha256(split/"split_manifest.csv")))
    tr, de = [cache_cases(cs, parent, meta, ref) for cs in (train, dev)]
    effects = torch.stack([control_effect(i["ref"]+(i["y"]*scales).sum(1), i["ref"]) for i in tr])
    norm = torch.cat((scales.mean()[None], effects.square().mean(0).sqrt().clamp(min=1.)))
    rows = assess(None,de,scales)
    parent_score = float((scores(rows)/norm.numpy()) @ [0.7,0.1,0.2])
    table = [dict(width=0, score=parent_score, epoch=0, parameters=sum(p.numel() for p in parent.parameters()))]
    all_rows = {"parent":rows}
    best_score, best_model, selected_name = parent_score, parent, weight_name
    shutil.copyfile(parent_dir/weight_name, out/weight_name)
    for width in (32,96):
        candidate, entry = fit_candidate(parent,size,width,tr,de,scales,norm,out)
        table.append(entry)
        all_rows[str(width)] = assess(candidate,de,scales)
        print(entry, flush=True)
        if entry["score"] < best_score:
            best_score,best_model,selected_name = entry["score"],candidate,f"memory_width{width}.pt"
    summary = record_metrics(out, {"ssnn":best_model},meta,dev)
    write_json(out/"development_summary.json",dict(status="PROVISIONAL_TRAIN_DEV",train_cases=len(train),
               development_cases=len(dev),models=summary,selection=table,normalizers_n=norm.tolist(),
               selected_weights=selected_name,**FLAGS))
    write_json(out/"control_metrics.json",all_rows)
    code=source_fingerprints()
    for p in (Path(__file__), ROOT/"flow_control/rom/taskb_ssnn_memory.py"):
        code[str(p.resolve().relative_to(ROOT))]=data.sha256(p)
    files={p.name:data.sha256(p) for p in out.iterdir() if p.is_file()}
    write_json(out/"freeze_manifest.json",dict(schema="taskB_ssnn_freeze_v1",status="PROVISIONAL_TRAIN_DEV",
               dataset=fingerprints,parent_freeze_sha256=data.sha256(parent_dir/"freeze_manifest.json"),
               code=code,models={"ssnn":selected_name},state_size=size,contract=freeze["contract"],files=files,**FLAGS))
    return 0
