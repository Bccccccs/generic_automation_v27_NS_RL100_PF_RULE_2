"""Refit the matched frozen-arm SS-NN study on A's verified incremental cohort."""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_ssnn as cli, taskb_ssnn_v2 as study
from flow_control.rom import taskb_ssnn_data as data
from flow_control.taskb_ssnn_data import validate_split_manifest

EXPECTED_SPLIT = "e13a1c5d80fc8e9e71e6b20154ee74fad826a830c14948f25feea65bedaaf7a0"
EXPECTED_ADD = "taskB_single_J19_q1p43_w0p05"


def code_hashes():
    code = study.code_hashes()
    path = "flow_control/cli/taskb_ssnn_v2_extension.py"
    code[path] = data.sha256(cli.ROOT / path)
    return code


def verify_extension(root, first, old, study_freeze):
    rows = validate_split_manifest(root)
    release = study.read_json(root / "version_fingerprints.json")
    if release["files"]["split_manifest.csv"] != EXPECTED_SPLIT:
        raise ValueError("增量分割发布指纹不符")
    for name, digest in release["files"].items():
        if Path(name).name != name or data.sha256(root / name) != digest:
            raise ValueError(f"增量数据发布文件指纹不符 {name}")
    cases, reference, dataset = data.load_released_dataset(root, study.DT, provisional=True)
    train = [c for c in cases if c.split == "train" and c.mask.any()]
    dev = [c for c in cases if c.split == "dev" and c.mask.any()]
    cli.bind_participation(dataset, train, dev)
    base = study_freeze["dataset"]
    before = base["participation"]
    after = dataset["participation"]
    added = [row for row in after["fit"] if row not in before["fit"]]
    if (after["selection"] != before["selection"] or [row for row in after["fit"] if row not in added] != before["fit"]
            or added != [{"case_id": EXPECTED_ADD, "family_id": "single_19_1430", "scored_steps": 3000}]):
        raise ValueError("增量数据并非约定的 51/10 训练扩展")
    prior_root = Path(base["dataset_manifest"]["path"]).parent
    for name, sha in base["inputs"].items():
        source = Path(name)
        if source.suffix != ".npz":
            continue
        path = str(root / source.relative_to(prior_root))
        if dataset["inputs"].get(path) != sha:
            raise ValueError(f"原训练/开发 NPZ 有变化 {source.name}")
    if (sum(row["split"] == "sealed" for row in rows) != 22
            or not np.array_equal(reference, data.read_reference(first / "off_reference.csv", study.DT))
            or data.sha256(old / "preprocessing.json") != study_freeze["files"]["preprocessing.json"]):
        raise ValueError("增量版封存边界、全关参考或因果流量映射有变")
    for name, digest in release["new_native_trajectory"].items():
        if dataset["inputs"].get(str(root / name)) != digest:
            raise ValueError(f"新增轨迹指纹不符 {name}")
    c = next(c for c in train if c.case_id == EXPECTED_ADD)
    if not np.array_equal(c.mask, np.arange(3500) >= 500):
        raise ValueError("新增训练轨迹的因果前缀掩码不符")
    dataset["incremental_release_sha256"] = data.sha256(root / "version_fingerprints.json")
    return train, dev, reference, dataset


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "historical-bundle", "baseline", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(argv)
    out = cli.reserve_output(a.output_dir, p)
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    code = code_hashes()
    root, first, old = (path.resolve() for path in (a.data_dir, a.historical_bundle, a.baseline))
    freeze_path = first / "freeze_manifest.json"
    prev = study.read_json(freeze_path)
    if prev["schema"] != study.SCHEMA or data.sha256(old / "freeze_manifest.json") != prev["baseline_ssnn_freeze_sha256"]:
        raise ValueError("增量重训要求首轮冻结包及同一旧基线")
    for name in ("selection.json", "study_plan.json", "timing_pilot.json",
                 "memory_width96.pt", "off_reference.csv", "preprocessing.json"):
        if data.sha256(first / name) != prev["files"][name]:
            raise ValueError(f"首轮冻结文件指纹不符 {name}")
    train, dev, reference, dataset = verify_extension(root, first, old, prev)
    meta = study.read_json(first / "preprocessing.json")
    parent = cli.load_weights("ssnn", first / "memory_width96.pt", prev["state_size"], study.DT)
    historical = study.read_json(first / "selection.json")
    arms = ("fixed_original", historical["candidates"][historical["champion"]]["arm"])
    if arms[1] not in ("learned_original", "learned_segmented"):
        raise ValueError("首轮获胜组没有可学习模式")
    plan = study.read_json(first / "study_plan.json")
    epochs = study.read_json(first / "timing_pilot.json")["common_epochs"]
    plan.update(arms=arms, cohort="validation.sim, 0.6000 s, 0.1 ms, 51 fit / 10 previous development",
                common_epochs=epochs, historical_model_freeze_sha256=data.sha256(freeze_path),
                rule="Same 80-epoch budget, same initial weights and seeds, fixed versus historical winning structure")
    cli.write_json(out / "study_plan.json", plan)
    for name in ("memory_width96.pt", "off_reference.csv", "preprocessing.json"):
        shutil.copyfile(first / name, out / name)
    scales = torch.tensor(meta["output_scale_n"], dtype=torch.float32)
    norms = torch.tensor(historical["fit_normalizers"], dtype=torch.float32)
    cached_train, cached_dev = (study.cache(cases, parent, meta, reference) for cases in (train, dev))
    predictions = {"frozen_width96": [cli.predict("ssnn", parent, meta, c.commands) for c in dev]}
    original, _ = study.metrics(predictions["frozen_width96"], dev, reference)
    candidates = {"frozen_width96": {"weights": "memory_width96.pt", "arm": "frozen_width96",
                                     "selection_score": study.score(original, norms.numpy())}}
    with (out / "training_history.jsonl").open("x") as logs:
        for arm in arms:
            for seed in plan["paired_seeds"]:
                key = f"{arm}_seed{seed}"
                candidates[key], predictions[key] = study.fit_arm(
                    out, parent, cached_train, cached_dev, dev, reference, plan, epochs, arm, seed, scales, norms, logs)
    arm_score = {arm: float(np.mean([c["selection_score"] for c in candidates.values() if c["arm"] == arm]))
                 for arm in ("frozen_width96", *arms)}
    chosen = min(arm_score, key=arm_score.get)
    champion = min((name for name, c in candidates.items() if c["arm"] == chosen),
                   key=lambda name: (candidates[name]["selection_score"], candidates[name].get("seed", 0)))
    predictions["zero_delta"] = [np.zeros_like(c.delta) for c in dev]
    development = {}
    phases = []
    for key, predicted in predictions.items():
        summary, cases = study.metrics(predicted, dev, reference)
        development[key] = {"summary": summary, "cases": cases}
        phases.extend(study.phase_results(key, predicted, dev, reference))
    with (out / "case_phase_region.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phases[0]))
        writer.writeheader()
        writer.writerows(phases)
    cli.write_json(out / "development_metrics.json", development)
    cli.write_json(out / "development_prediction_index.json",
                   study.publish_development(out, (*candidates, "zero_delta"), predictions, dev, reference))
    cli.write_json(out / "selection.json", {"arms_mean_score": arm_score, "champion": champion,
                                           "candidates": candidates, "fit_normalizers": norms.tolist(),
                                           "development_used_for_selection": True, "wall_seconds": time.perf_counter() - t0})
    if code_hashes() != code:
        raise ValueError("增量重训期间源码变化")
    files = {str(path.relative_to(out)): data.sha256(path) for path in sorted(out.rglob("*")) if path.is_file()}
    cli.write_json(out / "freeze_manifest.json", {
        "schema": study.SCHEMA, "status": "PROVISIONAL_TRAIN_DEV", "dataset": dataset, "code": code,
        "baseline_ssnn_freeze_sha256": prev["baseline_ssnn_freeze_sha256"],
        "historical_model_freeze_sha256": data.sha256(freeze_path),
        "models": {"ssnn": candidates[champion]["weights"]}, "champion": champion,
        "candidates": candidates, "files": files, "state_size": prev["state_size"],
        "contract": prev["contract"], **cli.FLAGS,
    })
    print(champion, arm_score, flush=True)
    return 0
