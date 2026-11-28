"""Short, independently checkpointed seed jobs for the paired B56 experiment."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_b56 as prior, taskb_b56_horizon as study
from flow_control.cli import taskb_ssnn as cli, taskb_ssnn_v2_extension as extension
from flow_control.rom import taskb_b56 as b56, taskb_ssnn_data as data


def cohort(plan):
    root = Path(plan["data_dir"])
    base = Path(plan["baseline"])
    if not plan["incremental"]:
        return prior.verified_cohort(root, Path(plan["split_release"]), base)
    previous = Path(plan["historical_ssnn"])
    old = prior.read_json(base / "freeze_manifest.json")
    old_sha = data.sha256(base / "freeze_manifest.json")
    first = prior.read_json(previous / "freeze_manifest.json")
    if old_sha != first["baseline_ssnn_freeze_sha256"]:
        raise ValueError("增量试验 SS-NN 基线不匹配")
    train, dev, ref, dataset = extension.verify_extension(root, previous, base, first)
    return train, dev, ref, dataset, old, old_sha


def inputs(plan):
    train, dev, ref, ds, parent, parent_sha = cohort(plan)
    base = Path(plan["baseline"])
    flow = prior.read_json(base / "preprocessing.json")
    flows = [b56.command_flow(c.commands, flow) for c in train]
    model = b56.new_model(b56.training_scaler(train, flows))
    tr = b56.tracks(model, flows, train)
    de = b56.tracks(model, [b56.command_flow(c.commands, flow) for c in dev])
    blocks = np.array([(i, start) for i, n in enumerate(tr.lengths) for start in range(0, n, study.MACRO)
                       if tr.mask[i, start:start + study.MACRO].any()])
    if any(n % study.MACRO for n in tr.lengths):
        raise ValueError("配对训练块跨越轨迹尾部")
    return model, tr, de, blocks, train, dev, ref, ds, parent, parent_sha


def historical_screen(origin, out, plan):
    chosen = prior.read_json(origin / "horizon_selection.json")
    history = prior.read_json(origin / "timing_pilot.json")
    plan["horizons"] = chosen["matched_horizons_steps"]
    plan["epochs"] = history["common_multistep_epochs"]
    plan["timing_pilot_sha256"] = data.sha256(origin / "timing_pilot.json")
    shutil.copyfile(origin / "timing_pilot.json", out / "timing_pilot.json")
    cli.write_json(out / "horizon_selection.json", chosen)
    model, _, de, _, _, dev, _, _, _, _ = inputs(plan)
    screen = []
    for h in study.HORIZONS:
        file = origin / f"screen_h{h}_seed42.pt"
        candidate = torch.load(file, map_location="cpu", weights_only=True)
        model.members[0].load_state_dict(candidate)
        score = b56.masked_rmse(model, b56.rollout(model, de, members=(model.members[0],)), dev)
        expected = chosen["screen"][str(h)]["best_member_masked_rmse_N"]
        np.testing.assert_allclose(score, expected, rtol=0, atol=0.005)
        shutil.copyfile(file, out / file.name)
        screen.append({"horizon_steps": h, "score": score, "sha256": data.sha256(file)})
    cli.write_json(out / "recovered_screen.json", screen)
    destination = out / "seed42"
    destination.mkdir()
    for h in plan["horizons"]:
        shutil.copyfile(out / f"screen_h{h}_seed42.pt", destination / f"h{h}.pt")
    cli.write_json(destination / "summary.json", [
        {**chosen["screen"][str(h)], "weights_sha256": data.sha256(destination / f"h{h}.pt")} for h in plan["horizons"]
    ])


def prepare(args, parser):
    required = (args.data_dir, args.baseline, args.previous_study)
    if any(x is None for x in required) or not (args.split_release or args.historical_ssnn):
        parser.error("准备需要数据目录、基线、上一试验及划分或历史 SS-NN 包")
    out = cli.reserve_output(args.output_dir, parser)
    base, origin = args.baseline.resolve(), args.previous_study.resolve()
    plan = {
        "data_dir": str(args.data_dir.resolve()), "baseline": str(base), "previous_study": str(origin),
        "split_release": str(args.split_release.resolve()) if args.split_release else None,
        "historical_ssnn": str(args.historical_ssnn.resolve()) if args.historical_ssnn else None,
        "incremental": args.historical_ssnn is not None, "native_dt_s": b56.DT, "seeds": b56.SEEDS,
        "cpu_threads_per_seed_job": study.THREADS, "exact_code": study.code_hashes(),
        "stage_code_sha256": data.sha256(Path(__file__)), "updates_per_epoch": study.UPDATES_PER_EPOCH,
        "cohort_verifier_sha256": data.sha256(Path(extension.__file__)),
        "mask": "same 500-step macroblocks and masked native samples within each seed across horizons",
        "contexts": "autonomous train prefixes, regenerated every 4 epochs, no force teacher forcing",
        "gradient": "2/10/50 ms are true native gradient windows at 20/100/500 steps",
        "checkpoint": "best masked case/region RMSE, evaluate every 4 and at final epoch, earliest tie",
        **cli.FLAGS,
    }
    if plan["incremental"]:
        chosen = prior.read_json(origin / "horizon_selection.json")
        plan["horizons"] = chosen["matched_horizons_steps"]
        plan["historical_frozen_ensembles"] = {}
        for h in plan["horizons"]:
            old = origin / f"h{h}"
            manifest = prior.read_json(old / "freeze_manifest.json")
            if manifest["horizon_selection"] != chosen or manifest["baseline_ssnn_freeze_sha256"] != data.sha256(base / "freeze_manifest.json"):
                raise ValueError("增量 B56 需要历史匹配时域及原 SS-NN 基线")
            record = old / "member_summary.json"
            if data.sha256(record) != manifest["files"][record.name]:
                raise ValueError("历史 B56 成员记录指纹不符")
            plan["epochs"] = prior.read_json(record)[0]["multistep_epochs"]
            plan["historical_frozen_ensembles"][str(h)] = data.sha256(old / "freeze_manifest.json")
        cli.write_json(out / "horizon_selection.json", chosen)
        cohort(plan)
    else:
        historical_screen(origin, out, plan)
    cli.write_json(out / "study_plan.json", plan)


def fit(out, plan, seed):
    destination = out / f"seed{seed}"
    destination.mkdir(exist_ok=False)
    model, tr, de, blocks, train, dev, _, _, _, _ = inputs(plan)
    index = b56.SEEDS.index(seed)
    member = model.members[index]
    pool = b56.training_windows(tr)
    warm_selection = np.random.default_rng(seed).integers(len(pool), size=b56.WINDOWS)
    warm_case_ids = {train[i].case_id for i in pool[warm_selection, 0]}
    draws = np.random.default_rng(seed).integers(len(blocks), size=study.BLOCKS_PER_UPDATE * study.UPDATES_PER_EPOCH)
    multi_case_ids = {train[i].case_id for i in blocks[draws, 0]}
    if warm_case_ids | multi_case_ids != {c.case_id for c in train}:
        raise ValueError("本种子声明的训练参与者未全部覆盖")
    states = study.warmup(model, member, tr, pool, seed)
    rows = []
    with (destination / "training_log.csv").open("x", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(("seed", "horizon_steps", "multistep_epoch", "updates", "scored_steps", "nll",
                      "optimizer_seconds", "context_seconds", "dev_masked_rmse_N"))
        for h in plan["horizons"]:
            weights, row = study.train_member(model, member, states, tr, de, dev, blocks, seed, h, plan["epochs"],
                                               log, stream)
            file = destination / f"h{h}.pt"
            torch.save(weights, file)
            rows.append({**row, "weights_sha256": data.sha256(file), "warmup_cases": len(warm_case_ids),
                         "multistep_cases": len(multi_case_ids), "unique_fit_cases": len(warm_case_ids | multi_case_ids)})
    cli.write_json(destination / "summary.json", rows)


def freeze(out, plan):
    model, _, de, _, _, dev, ref, ds, parent, parent_sha = inputs(plan)
    selected = prior.read_json(out / "horizon_selection.json")
    results = {}
    for h in plan["horizons"]:
        rows, weights = [], []
        for seed in b56.SEEDS:
            directory = out / f"seed{seed}"
            row, = (row for row in prior.read_json(directory / "summary.json") if row["horizon_steps"] == h)
            file = directory / f"h{h}.pt"
            if data.sha256(file) != row["weights_sha256"] or row["multistep_epochs"] != plan["epochs"]:
                raise ValueError(f"成员证据不符 {seed}/{h}")
            rows.append(row)
            weights.append(torch.load(file, map_location="cpu", weights_only=True))
        results[str(h)] = study.freeze_ensemble(out / f"h{h}", model, weights, rows, ds, plan,
                                                out / "study_plan.json", Path(plan["baseline"]), parent,
                                                parent_sha, dev, de, ref, plan["exact_code"], selected)
    cli.write_json(out / "horizon_comparison.json", {"status": "PROVISIONAL_TRAIN_DEV",
                                                    "matched_ensembles": results, **cli.FLAGS})
    print(study.json_summary(results), flush=True)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "fit", "freeze"), required=True)
    parser.add_argument("--seed", choices=b56.SEEDS, type=int)
    for name in ("data-dir", "baseline", "previous-study", "split-release", "historical-ssnn", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=name == "output-dir")
    args = parser.parse_args(argv)
    torch.set_num_threads(study.THREADS)
    torch.use_deterministic_algorithms(True)
    if args.stage == "prepare":
        prepare(args, parser)
    else:
        out = args.output_dir.resolve()
        plan = prior.read_json(out / "study_plan.json")
        if (study.code_hashes() != plan["exact_code"] or data.sha256(Path(__file__)) != plan["stage_code_sha256"]
                or data.sha256(Path(extension.__file__)) != plan["cohort_verifier_sha256"]):
            raise ValueError("已登记的分阶段训练代码指纹不匹配")
        if args.stage == "fit":
            if args.seed is None:
                parser.error("--stage fit 需要 --seed")
            fit(out, plan, args.seed)
        else:
            freeze(out, plan)
    return 0
