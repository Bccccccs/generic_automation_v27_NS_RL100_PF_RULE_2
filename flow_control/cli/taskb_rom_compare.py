"""Native-time signed-response and ARX comparisons against the frozen November v3."""

import argparse
import csv
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from flow_control.cli import taskb_ssnn as cli, taskb_v3 as v3
from flow_control.rom import taskb_ssnn as baseline, taskb_ssnn_data as data
from flow_control.rom.taskb_signed_kernel import fit_library, interaction_features, predict_library


ROOT = cli.ROOT
DT = data.SOLVER_DT
DATA = ROOT / "artifacts/taskB_v3_data_20261125_trial03"
MODEL = ROOT / "artifacts/taskB_v3_model_20261125_trial01"
VALID = ROOT / "artifacts/taskB_v3_multiport_validation_20261125_trial01"
COLLECTED = ROOT / "runs/taskB_collect_bidirectional_20261125_trial01/collected"
ANCHOR = "e0e56af46a2bf4456a7f3200d2231b224b4576cde50f9c1087be8e2a8a10602d"
WEIGHTS = (0.0, .25, .50, 1.0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, expected):
    require(data.sha256(path) == expected, f"文件指纹不符 {path}")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(pred, obs, ref):
    diff = pred - obs
    total_ref = ref.sum(axis=1)
    tcfd = total_ref + obs.sum(axis=1)
    tp = total_ref + pred.sum(axis=1)
    rmse = np.sqrt(np.mean(diff**2, axis=0))
    row = {"wave_rmse_N": rmse.mean(), "mean_error_N": (tp-tcfd).mean(),
           "rms_error_N": tp.std()-tcfd.std(), "cfd_rms_change_N": tcfd.std()-total_ref.std(),
           "pred_rms_change_N": tp.std()-total_ref.std(), "cfd_mean_change_N": (tcfd-total_ref).mean(),
           "pred_mean_change_N": (tp-total_ref).mean()}
    row.update(zip((name + "_rmse_N" for name in data.FORCES), rmse))
    return row


def scores(model, case, kind, cohort, pred, obs, ref):
    require(pred.shape == obs.shape == ref.shape and np.isfinite(pred).all(), f"波形维度或数值不符 {case}")
    for window, n in (("full", len(obs)), ("recovery", 3000), ("tail", 1000)):
        yield {"model": model, "cohort": cohort, "case_id": case, "kind": kind, "window": window, "steps": n,
               **metrics(pred[-n:], obs[-n:], ref[-n:])}


def summaries(rows):
    results = []
    for cohort in sorted({r["cohort"] for r in rows}):
        for scope in ("all", "single", "pair", "switch"):
            for model in sorted({r["model"] for r in rows}):
                for window in ("full", "recovery", "tail"):
                    group = [r for r in rows if r["model"] == model and r["cohort"] == cohort
                             and r["window"] == window and (scope == "all" or r["kind"] == scope)]
                    if not group:
                        continue
                    row = {"cohort": cohort, "kind": scope, "model": model, "window": window, "cases": len(group)}
                    row["wave_rmse_N"] = np.mean([r["wave_rmse_N"] for r in group])
                    for name in ("mean", "rms"):
                        row[name + "_mae_N"] = np.mean([abs(r[name + "_error_N"]) for r in group])
                        row[name + "_direction_correct"] = sum(np.sign(r["cfd_"+name+"_change_N"]) ==
                                                               np.sign(r["pred_"+name+"_change_N"]) for r in group)
                    for name in data.FORCES:
                        field = name+"_rmse_N"
                        row[field] = np.mean([r[field] for r in group])
                    results.append(row)
    return results


def interaction_fit(train, library, reference, out):
    groups = {}
    samples = []
    for c in train:
        if c.kind == "single":
            continue
        features = interaction_features(c.commands)
        base = predict_library(library, c.commands)
        # One equal weight per case inside each family, with historical duplicate prefixes removed.
        f = features[c.mask]
        r = (c.delta - base)[c.mask]
        grams = groups.setdefault(c.family_id, [])
        grams.append((f.T @ f / len(f), f.T @ r / len(f)))
        samples.append((c, features, base))
    stats = {g: (np.mean([v[0] for v in items], axis=0), np.mean([v[1] for v in items], axis=0))
             for g, items in groups.items()}

    def fit(excluded=None):
        used = [pair for family, pair in stats.items() if family != excluded]
        return np.linalg.solve(np.mean([v[0] for v in used], axis=0) + .01*np.eye(used[0][0].shape[0]),
                               np.mean([v[1] for v in used], axis=0))

    fold_weights = {key: fit(key) for key in groups}
    rows = []
    for c, features, base in samples:
        residual = features @ fold_weights[c.family_id]
        ref = reference[:len(base)]
        for weight in WEIGHTS:
            pred = base + weight * residual
            for window, start in (("full", 0), ("tail", len(pred)-1000)):
                row = metrics(pred[start:], c.delta[start:], ref[start:])
                rows.append({"case_id": c.case_id, "family": c.family_id, "shrink": weight, "window": window, **row})
    write_rows(out / "interaction_training_family_cv.csv", rows)
    # Equal family and equal window weights. Normalize to the uncorrected library at each window/metric.
    def aggregate(w, window, field):
        return np.mean([np.mean([abs(r[field]) for r in rows if r["family"] == family and r["shrink"] == w
                                 and r["window"] == window]) for family in groups])
    criteria = [(w, np.mean([aggregate(w, window, term) / aggregate(0., window, term)
                             for window in ("full", "tail") for term in ("wave_rmse_N", "rms_error_N")]))
                for w in WEIGHTS]
    selected = min(criteria, key=lambda item: (item[1], item[0]))[0]
    cli.write_json(out / "interaction_selection.json", {"families": sorted(groups), "scores": dict(criteria),
                   "selected": selected, "ridge": .01, "criteria": "family-macro full/tail waveform RMSE and RMS-change MAE ratios"})
    return fit(), selected


def run(out):
    started = time.perf_counter()
    torch.set_num_threads(1)
    verify(MODEL/"freeze_manifest.json", ANCHOR)
    frozen = v3.read_json(MODEL/"freeze_manifest.json")
    lock = v3.read_json(MODEL/"prospective_lock.json")
    require(lock["model_sha256"] == ANCHOR, "已有前瞻预测锁不符")
    for name in ("off_reference.csv", "preprocessing.json", frozen["backbone_weights"]):
        verify(MODEL/name, frozen["files"][name])
    for name in ("data_contract.json", "dataset_manifest.csv", "split_manifest.csv", "prospective_commands.json"):
        verify(DATA/name, frozen["dataset"]["inputs"][str(DATA/name)])
    cases, reference, ds = data.load_released_dataset(DATA, DT, provisional=True)
    np.testing.assert_array_equal(reference, data.read_reference(MODEL/"off_reference.csv", DT))
    train = [c for c in cases if c.split == "train"]
    dev = [c for c in cases if c.split == "dev"]
    for subset, role, count in ((train, "fit", 82), (dev, "selection", 10)):
        require(len(subset) == count and {c.case_id for c in subset} == {
            x["case_id"] for x in frozen["dataset"]["participation"][role]}, f"队列不匹配 {role}")
    planned = v3.read_json(DATA/"prospective_commands.json")
    require(set(planned) == set(lock["cases"]) and len(planned) == 12, "开发工况资格不匹配")
    manifest = {r["case_id"]: r for r in read_rows(DATA/"dataset_manifest.csv")}
    require(all(manifest[k]["split"] == "development" for k in planned), "多口开放划分不符")
    src = ["scripts/workflow.py", "flow_control/cli/taskb_rom_compare.py", "flow_control/rom/taskb_signed_kernel.py",
           "flow_control/rom/taskb_ssnn.py", "flow_control/rom/taskb_ssnn_data.py"]
    cli.write_json(out/"plan.json", {"snapshot_s": .6, "native_dt_s": DT, "fit": [c.case_id for c in train],
        "historical_selection": [c.case_id for c in dev], "already_scored_development": sorted(planned),
        "point_models": ["zero", "existing_arx", "existing_signed_fir", "event_library", "interaction_fixed",
                         "interaction_cv", "frozen_v3"], "fixed_interaction_weight": 1, "cv_weights": WEIGHTS,
        "historical_selection_rule": "smallest full-window historical RMS-change MAE among eligible nonzero candidates, then waveform RMSE",
        "activation": "interpolate by signed amplitude, hold final observed activation if duration exceeds support",
        "recovery": "interpolate positive and negative amplitudes separately, interpolate observed pulse widths; boundary width scale uses 100ms saturating dose; after measured 300ms exponentially taper final response with tau 50ms",
        "evaluation": "equal case and equal region, full/recovery/last100ms; 12 previous public development cases are retrospective",
        "source_sha256": {f: data.sha256(ROOT/f) for f in src}, "sealed_opened": False, **cli.FLAGS})
    print("Validated 82 fit + 10 historical cases, 12 command-only evaluation cases", flush=True)
    mapping = v3.read_json(MODEL/"preprocessing.json")
    scaled = [baseline.predict_flow(c.commands, np.asarray(mapping["flow_retention"]), np.asarray(mapping["flow_gain"])) /
              mapping["input_scale_kg_s"] for c in train]
    targets = [c.delta / mapping["output_scale_n"] for c in train]
    masks = [c.mask for c in train]
    arx, stability = baseline.fit_arx(scaled, targets, masks, data.STRIDE)
    fir = baseline.fit_pulses(train, scaled, targets, data.STRIDE)
    require(stability["final_spectral_radius"] < 1, "ARX 不稳定")
    np.save(out/"arx.npy", arx)
    np.save(out/"signed_fir.npy", fir)
    cli.write_json(out/"arx_stability.json", stability)
    print("Fitted native free-running ARX and signed FIR", flush=True)
    library = fit_library(train)
    correction, shrink = interaction_fit(train, library, reference, out)
    np.save(out/"interaction.npy", correction)
    for name in ("preprocessing.json",):
        shutil.copy2(MODEL/name, out/name)
    compressed = {}
    for (jet, sign), levels in library.items():
        for q, (on, releases) in levels.items():
            prefix = f"j{data.JETS[jet]:02d}_{'p' if sign > 0 else 'm'}_{q}"
            compressed[prefix+"_on"] = on
            for width, rec in releases.items():
                compressed[prefix+f"_off_{width}"] = rec
    np.savez_compressed(out/"single_library.npz", **compressed)
    backbone = v3.load_backbone(MODEL/frozen["backbone_weights"])
    pred_dir = out/"predictions"
    pred_dir.mkdir()
    hashes, commands = {}, {}
    for c in dev:
        commands[c.case_id] = c.commands
    for key, item in planned.items():
        schedule = Path(item["schedule"])
        verify(schedule, lock["cases"][key]["sha256"])
        commands[key] = data.read_commands(schedule, DT)
    for key, u in commands.items():
        simple = predict_library(library, u)
        extra = interaction_features(u) @ correction
        if key in planned:
            file = MODEL/"prospective"/key/"predictions.csv"
            verify(file, lock["cases"][key]["prediction"]["output_sha256"])
            v3_delta = data.read_csv(file, data.DELTAS)
        else:
            v3_delta = cli.predict("ssnn", backbone, mapping, u)
        pred = dict(zero=np.zeros_like(u), existing_arx=cli.predict("arx", arx, mapping, u),
                    existing_signed_fir=cli.predict("pulse", fir, mapping, u), event_library=simple,
                    interaction_fixed=simple+extra, interaction_cv=simple+shrink*extra, frozen_v3=v3_delta)
        f = pred_dir/(key+".npz")
        np.savez_compressed(f, **pred)
        hashes[key] = data.sha256(f)
        cut = len(u)//3
        np.testing.assert_allclose(predict_library(library, u[:cut]), simple[:cut], rtol=0, atol=1e-9)
        np.testing.assert_allclose(interaction_features(u[:cut]) @ correction, extra[:cut], rtol=0, atol=1e-9)
    zero = np.zeros((4000, 6))
    np.testing.assert_array_equal(predict_library(library, zero), zero)
    np.testing.assert_array_equal(interaction_features(zero) @ correction, zero)
    weights = {f.name: data.sha256(f) for f in out.glob("*.np*")}
    cli.write_json(out/"prediction_lock.json", {"frozen_v3_sha256": ANCHOR, "forecasts": hashes, "weights": weights,
                   "public_scoring_raw_opened_by_run": False, "sealed_read": False, "fit_dataset_manifest": ds["dataset_manifest"]})
    print("Locked all model forecasts for 22 cases", flush=True)
    rows = []

    def score_one(key, kind, cohort, obs):
        f = pred_dir/(key+".npz")
        verify(f, hashes[key])
        with np.load(f, allow_pickle=False) as z:
            for name in z.files:
                rows.extend(scores(name, key, kind, cohort, z[name], obs, reference[:len(obs)]))

    for c in dev:
        score_one(c.case_id, "single", "historical10", c.delta)
    historic = summaries(rows)
    eligible = [r for r in historic if r["kind"] == "all" and r["window"] == "full" and
                r["model"] in ("existing_arx", "existing_signed_fir", "event_library", "frozen_v3")]
    chosen = min(eligible, key=lambda r: (r["rms_mae_N"], r["wave_rmse_N"]))
    cli.write_json(out/"historical_selection.json", {"winner": chosen["model"],
        "rule": "historical10 full RMS MAE then wave RMSE; two interaction variants identical to event_library on all singles",
        "candidate_metrics": [{k: float(r[k]) if k != "model" else r[k] for k in ("model","rms_mae_N","wave_rmse_N")} for r in eligible]})
    receipts = v3.read_json(VALID/"quality_receipts.json")
    published = {(r["case_id"], r["window"]):r for r in read_rows(VALID/"case_metrics.csv")}
    for key in planned:
        require(key in receipts, f"没有已放行开发评分收据 {key}")
        file = COLLECTED/key/"merged_raw/timeseries.csv"
        verify(file, receipts[key]["raw_sha256"])
        cols = ("physical_time", *data.COMMANDS, *("fc_load_"+s[3:] for s in data.FORCES))
        table = data.read_csv(file, cols, require_zero=data.OTHER_COMMANDS)
        np.testing.assert_allclose(table[:, 0], data.model_times(len(table), DT), rtol=0, atol=data.TIME_ATOL)
        np.testing.assert_array_equal(table[:, 1:7], commands[key])
        score_one(key, manifest[key]["kind"], "public12", table[:, 7:] - reference[:len(table)])
    for row in rows:
        if row["cohort"] == "public12" and row["model"] == "frozen_v3":
            old = published[row["case_id"], row["window"]]
            for field in ("wave_rmse_N", "mean_error_N", "rms_error_N"):
                np.testing.assert_allclose(row[field], float(old[field]), rtol=0, atol=1e-7)
    write_rows(out/"case_metrics.csv", rows)
    write_rows(out/"summary.csv", summaries(rows))
    cli.write_json(out/"verification.json", {"status": "COMPLETE_OFFLINE", "seconds": time.perf_counter()-started,
                   "matched_public_v3_windows":36, "public_v3_agreement_N":1e-7, "causal_prefix_checked_cases":22,
                   "zero_input_exact_event_and_interaction":True, "historical_winner":chosen["model"],
                   "independent_snapshots":1, "sealed_read":False, **cli.FLAGS})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    out = cli.reserve_output(args.output_dir, parser)
    run(out)
    return 0
