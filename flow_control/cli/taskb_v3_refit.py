"""Refit the preselected v3 architectures, reserving prospective families for locked predictions."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_ssnn as cli, taskb_ssnn_data as audit
from flow_control.cli import taskb_ssnn_v2 as point, taskb_v3 as v3
from flow_control.rom import taskb_ssnn_data as data
from flow_control.taskb_ssnn_data import _validate_split_manifests, validate_split_manifest

read = v3.read_json
write = cli.write_json
check = audit.require


def verified_baseline(root):
    freeze = root / "freeze_manifest.json"
    check(data.sha256(freeze) == v3.BASE_SHA, "historical v2 freeze fingerprint mismatch")
    old = read(freeze)
    for name in ("memory_width96.pt", v3.BACKBONE, "preprocessing.json", "off_reference.csv",
                 "study_plan.json", "selection.json", "timing_pilot.json"):
        check(data.sha256(root / name) == old["files"][name], f"baseline fingerprint mismatch: {name}")
    return old


def prepare_dataset(out, collection, plans, baseline):
    old = verified_baseline(baseline)
    old_split = Path(old["dataset"]["split_manifest"]["path"])
    check(data.sha256(old_split) == v3.SPLIT_SHA, "historical split changed")
    historical = {r["case_id"]: r for r in _validate_split_manifests(old_split.parent, v3.SPLIT_SHA)}
    training, queue = (plans / name for name in ("taskB_training_plan.json", "taskB_queue_plan.json"))
    planned = audit.read_plan(training, queue)
    check(set(planned) == set(historical), "planned case identifiers changed")
    selected = {r["case_id"] for r in old["dataset"]["participation"]["selection"]}
    arrays, records, standards = {}, {}, {}
    prospective = {}
    for key, row in planned.items():
        split = row["split"]
        check(all(row[f] == historical[key][f] for f in ("family_id", "family_split", "split", "kind", "mirror_id")),
              f"historical split changed: {key}")
        if split == "development" and key not in selected:
            schedule = Path(row["case"]["case"]) / "input/actuation_schedule.csv"
            prospective[key] = {"schedule": str(schedule), "sha256": data.sha256(schedule),
                                "family_id": row["family_id"]}
        if split not in ("train", "reference") and key not in selected:
            records[key] = dict(state="labels_unopened", raw_steps=0)
            continue
        case_dir = collection / "collected" / key
        integrity = read(case_dir / "integrity.json")
        quality = read(case_dir / "standard/quality_report.json")
        check(integrity["raw_integrity_passed"] and quality["run_success_flag"]
              and integrity["rows"] == quality["num_timeseries_rows"] == len(row["u"]), key)
        terminals = [Path(path).parents[1] for path in integrity["sources"] if audit.finished(Path(path).parents[1])]
        check(len(terminals) == 1, f"expected one successful terminal segment: {key}")
        terminal = terminals[0]
        original = Path(row["case"]["case"]).resolve()
        actual, forces, report = audit.audit_terminal(terminal, original, row["u"])
        check(report["force_monitor_match"] and report["direction_contract_match"], f"force monitor failed: {key}")
        table = audit.numeric_csv(case_dir / "merged_raw/timeseries.csv")
        check(np.array_equal(audit.columns(table, audit.FORCE), forces)
              and np.array_equal(-audit.columns(table, audit.ACTUAL), actual)
              and np.array_equal(audit.columns(table, audit.COMMAND), row["u"])
              and np.array_equal(audit.ticks(table["physical_time"]), audit.ticks(data.model_times(len(forces), v3.DT))),
              f"merged data differs from source lineage: {key}")
        standards[key] = {"quality_sha256": data.sha256(case_dir / "standard/quality_report.json"),
                          "warnings": quality["warnings"], "merged_sha256": data.sha256(case_dir / "merged_raw/timeseries.csv")}
        arrays[key] = (actual, forces)
        records[key] = dict(state="raw_complete", terminal=str(terminal), **report)
        print("Audited", key, flush=True)
    check(len(arrays) == 94 and len(selected) == 10 and len(prospective) == 12, "unexpected cohort")
    audit.write_artifacts(out, planned, arrays, records, training, queue, collection)
    write(out / "standard_receipts.json", standards)
    write(out / "prospective_commands.json", prospective)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("data", "train"), required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--collection", type=Path)
    parser.add_argument("--plans", type=Path)
    parser.add_argument("--data-dir", type=Path)
    a = parser.parse_args(argv)
    if a.stage == "data" and (not a.collection or not a.plans) or a.stage == "train" and not a.data_dir:
        parser.error("data requires --collection and --plans, train requires --data-dir")
    out = cli.reserve_output(a.output_dir, parser)
    if a.stage == "data":
        prepare_dataset(out, a.collection.resolve(), a.plans.resolve(), a.baseline.resolve())
    else:
        train(out, a.data_dir.resolve(), a.baseline.resolve())
    return 0


def train(out, source, baseline):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old = verified_baseline(baseline)
    code = {**v3.code_hashes(), **point.code_hashes()}
    for name in ("taskb_v3_refit", "taskb_ssnn_data"):
        path = f"flow_control/cli/{name}.py"
        code[path] = data.sha256(cli.ROOT / path)
    cases, reference, ds = data.load_released_dataset(source, v3.DT, provisional=True)
    train_cases = [case for case in cases if case.split == "train"]
    dev = [case for case in cases if case.split == "dev"]
    selected = {r["case_id"] for r in old["dataset"]["participation"]["selection"]}
    check(len(train_cases) == 82 and len(dev) == 10 and selected == {c.case_id for c in dev}
          and all(c.mask.any() for c in cases), "unexpected active fit or selection cohort")
    check(np.array_equal(reference, data.read_reference(baseline / "off_reference.csv", v3.DT)),
          "reference mismatch")
    cli.bind_participation(ds, train_cases, dev)
    prospective = read(source / "prospective_commands.json")
    manifest = validate_split_manifest(source)
    check(set(prospective) == {r["case_id"] for r in manifest if r["split"] == "development"} - selected
          and len(prospective) == 12, "unexpected prospective command cohort")
    for filename in ("prospective_commands.json", "standard_receipts.json", "quality_report.json"):
        ds["inputs"][str(source / filename)] = data.sha256(source / filename)
    write(out / "dataset_receipt.json", ds)
    settings = read(baseline / "study_plan.json")
    epochs = read(baseline / "timing_pilot.json")["common_epochs"]
    head_epochs = 40
    plan = {"architecture": "learned_original + colored_adaptive", "fit": len(train_cases),
            "development_for_selection": len(dev), "prospective_command_only": sorted(prospective),
            "point_epochs": epochs, "residual_epochs": head_epochs, "seeds": list(v3.rom.SEEDS),
            "point_settings": settings["optimizer"], "point_loss": settings["loss_weights_original"],
            "point_selection": settings["selection"], "probability_selection": "lowest historical dev joint NLL among paired seeds",
            "source_point_freeze_sha256": v3.BASE_SHA, "sealed_labels_read": False,
            "code": v3.code_hashes(), "all_source_hashes": code, **cli.FLAGS}
    write(out / "study_plan.json", plan)
    for name in ("off_reference.csv", "preprocessing.json"):
        shutil.copyfile(baseline / name, out / name)
    mapping = read(out / "preprocessing.json")
    parent = cli.load_weights("ssnn", baseline / "memory_width96.pt", old["state_size"], v3.DT)
    scales = torch.tensor(mapping["output_scale_n"], dtype=torch.float32)
    norms = torch.tensor(read(baseline / "selection.json")["fit_normalizers"], dtype=torch.float32)
    train_cache = point.cache(train_cases, parent, mapping, reference)
    dev_cache = point.cache(dev, parent, mapping, reference)
    points = {}
    with (out / "point_training.jsonl").open("x") as log:
        for seed in v3.rom.SEEDS:
            row, _ = point.fit_arm(out, parent, train_cache, dev_cache, dev, reference, settings, epochs,
                                   "learned_original", seed, scales, norms, log)
            points[row["weights"]] = row
    del train_cache, dev_cache
    backbone = min(points, key=lambda key: points[key]["selection_score"])
    model = v3.load_backbone(out / backbone)
    prior = v3.load_backbone(baseline / v3.BACKBONE)
    comparison = {}
    for key, net in (("refit", model), ("historical", prior), ("zero_delta", None)):
        pred = [cli.predict("ssnn", net, mapping, c.commands) if net is not None else np.zeros_like(c.delta)
                for c in dev]
        summary, rows = point.metrics(pred, dev, reference)
        comparison[key] = {"summary": summary, "cases": rows}
    write(out / "point_selection.json", {"winner": backbone, "weights_sha256": data.sha256(out / backbone),
                                         "seeds": points, "development": comparison})
    cache = v3.cache_trajectories(out, train_cases, dev, model, mapping)
    arrays = v3.tensors(cache)
    n = len(train_cases)
    sigma = v3.rom.white_sigma(arrays[2][:n], arrays[1][:n], arrays[3][:n])
    torch.save({"sigma": sigma}, out / "white.pt")
    white = v3.case_scores(None, sigma, arrays, range(n, n + len(dev)), cache["case_ids"])
    output_scale = cache["output_scale_n"].tolist()
    del cache, arrays
    write(out / "white_development.json", white)
    write(out / "timing_pilot.json", {"common_epochs": head_epochs, "budget": "fixed historical 40 epochs",
                                      "sha256_cache": data.sha256(out / "residual_cache.npz"),
                                      "plan_sha256": data.sha256(out / "study_plan.json"),
                                      "dataset_receipt_sha256": data.sha256(out / "dataset_receipt.json")})
    candidates = {"white": {"arm": "white", "weights": "white.pt",
                             "development_joint_score": float(np.mean([r["joint_score"] for r in white]))}}
    for seed in v3.rom.SEEDS:
        v3.fit(out, "colored_adaptive", seed)
        key = f"colored_adaptive_seed{seed}"
        candidates[key] = {**read(out / key / "summary.json"), "weights": f"{key}/head.pt"}
    best = min((k for k in candidates if k != "white"), key=lambda k: candidates[k]["development_joint_score"])
    write(out / "selection.json", {"champion": best, "candidates": candidates, "point_weights": backbone})
    check(all(data.sha256(cli.ROOT / p) == sha for p, sha in code.items()), "source changed during fitting")
    names = [p for p in out.rglob("*") if p.is_file() and p.name != "residual_cache.npz"]
    freeze = {"schema": v3.SCHEMA, "status": "PROVISIONAL_TRAIN_DEV", "champion": best,
              "backbone_weights": backbone, "dataset": ds, "candidates": candidates, "code": code,
              "output_scale_n": output_scale, "source_backbone_freeze_sha256": v3.BASE_SHA,
              "files": {str(p.relative_to(out)): data.sha256(p) for p in names},
              "contract": {"start_s": data.START, "dt_s": v3.DT, "particles": v3.rom.PARTICLES,
                           "particle_seed": v3.rom.PARTICLE_SEED, "command_columns": data.COMMANDS,
                           "delta_columns": data.DELTAS, "absolute_columns": data.FORCES,
                           "sampling": "right_endpoint", "particle_axes": ["particle", "time", "region"]}, **cli.FLAGS}
    write(out / "freeze_manifest.json", freeze)
    print("Frozen", backbone, best, flush=True)
    locked = {}
    for key, item in prospective.items():
        schedule = Path(item["schedule"])
        check(data.sha256(schedule) == item["sha256"], f"prospective command changed: {key}")
        target = out / "prospective" / key
        v3.run_predict(out, best, schedule, target, v3.rom.PARTICLE_SEED)
        locked[key] = {**item, "prediction": read(target / "prediction_manifest.json")}
    write(out / "prospective_lock.json", {"model_sha256": data.sha256(out / "freeze_manifest.json"),
                                          "cases": locked, "labels_opened": False})
