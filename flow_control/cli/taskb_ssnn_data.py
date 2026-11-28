"""Audit the Task B bidirectional collection and stage SS-NN trajectories."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from flow_control.taskb_ssnn_data import (
    DT, JETS, LOAD_COLUMNS, SCHEMA, SPLIT_FIELDS, SPLIT_MANIFEST, START,
    _validate_split_manifests,
)

COMMAND = [f"cmd_massflow_{i:02d}" for i in range(1, 25)]
ACTUAL = [f"actual_massflow_{i:02d}" for i in range(1, 25)]
FORCE = [name.replace("Fz_", "fc_load_") for name in LOAD_COLUMNS]
JET_INDEX = np.array(JETS) - 1
TOL = 1e-8
ROOT_HASH = "f2403b08ddf584b4049ef8837c2804645f867cc5d290547bfdd2cf16fdcb90aa"
SNAPSHOT_HASH = "feac35a479efd2802fee05e1b1eb520dbe22ee7356e7b4cecfd343aa522a9fa2"
LONG = "taskB_reference_long"
SHORT = "taskB_pilot_off"
PRIORITY = {"train": 0, "development": 1, "sealed": 2}
DEV_PAIRS = {(2, 11), (3, 17), (9, 19)}
SEALED_PAIRS = {(2, 19), (3, 9), (11, 17)}
DEV_SINGLES = {(9, 2145), (17, 1430), (3, 2860)}
SEALED_SINGLES = {(3, 1430), (19, 2860), (11, 715)}
DEV_SWITCH = (9, 2)
SEALED_SWITCH = (17, 9)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows):
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_csv(path):
    with path.open(newline="") as handle:
        header = next(csv.reader(handle))
        values = np.loadtxt(handle, delimiter=",", ndmin=2)
    require(values.shape[0] > 0 and values.shape[1] == len(header)
            and len(set(header)) == len(header) and np.isfinite(values).all(),
            f"malformed or non-finite CSV: {path}")
    return {name: values[:, index] for index, name in enumerate(header)}


def ticks(values):
    grid = np.rint(np.asarray(values) / DT).astype(int)
    require(np.all(np.abs(np.asarray(values) - grid * DT) <= TOL), "off-grid time")
    return grid


def columns(table, names):
    return np.column_stack([table[name] for name in names])


def planned_commands(case):
    start, end = ticks([case["start"], case["end"]])
    require(start == ticks(START) and end > start, "invalid planned time span")
    commands = np.zeros((end - start, 24))
    for begin, finish, jets in case["events"]:
        lo, hi = ticks([begin, finish]) - start
        require(0 <= lo < hi <= len(commands), "invalid planned event")
        for jet, flow in jets.items():
            jet = int(jet)
            require(jet in JETS and np.isfinite(flow) and flow != 0
                    and np.all(commands[lo:hi, jet - 1] == 0), "invalid or overlapping planned jet")
            commands[lo:hi, jet - 1] = flow
    recorded = numeric_csv(Path(case["case"]) / "input/actuation_schedule.csv")
    require(np.array_equal(ticks(recorded["t_start"]), np.arange(start, end))
            and np.array_equal(ticks(recorded["t_end"]), np.arange(start + 1, end + 1))
            and np.allclose(columns(recorded, COMMAND), commands, rtol=0, atol=TOL)
            and case["audit"]["rows"] == len(commands) and case["audit"]["passed"],
            f"plan/schedule mismatch: {case['id']}")
    return commands


def family(case):
    events = case["events"]
    if not events:
        return "reference", "shared_all_off", "reference"
    jets = tuple(int(j) for _, _, channels in events for j in sorted(channels, key=int))
    if len(events) > 1:
        kind = "switch"
        key = jets
        split = "development" if key == DEV_SWITCH else "sealed" if key == SEALED_SWITCH else "train"
    elif len(jets) > 1:
        kind = "pair"
        key = tuple(sorted(jets))
        split = "development" if key in DEV_PAIRS else "sealed" if key in SEALED_PAIRS else "train"
    else:
        kind = "single"
        key = (jets[0], round(abs(next(iter(events[0][2].values()))) * 1000))
        split = "development" if key in DEV_SINGLES else "sealed" if key in SEALED_SINGLES else "train"
    return kind, f"{kind}_" + "_".join(map(str, key)), split


def read_plan(training_path, queue_path):
    training = read_json(training_path)
    formal = {case["id"]: case for case in training["cases"]}
    queue = read_json(queue_path)["cases"]
    require(len(formal) == 128 and len(queue) == 135
            and len({case["id"] for case in queue}) == 135, "unexpected plan cardinality")
    diagnostics = set(training["diagnostic_ids"])
    require({case["id"] for case in queue} == set(formal) | diagnostics
            and len(diagnostics) == 7 and not set(formal) & diagnostics
            and not set(formal) & set(training["excluded_periodic_ids"]), "ambiguous queue membership")
    planned = {}
    for i, case in enumerate(queue, 1):
        key = case["id"]
        if key in formal:
            for field in ("case", "start", "end", "events"):
                require(case[field] == formal[key][field], f"formal/queue mismatch: {key}")
        u = planned_commands(case)
        kind, family_id, family_split = family(case)
        planned[key] = dict(case=case, index=i, u=u, kind=kind, family_id=family_id,
                            family_split=family_split,
                            split="diagnostic" if key in diagnostics else family_split,
                            mirror_id=case.get("blowing_counterpart") or "")
    mirrors = [row for row in planned.values() if row["mirror_id"]]
    require(len(mirrors) == 63 and len({row["mirror_id"] for row in mirrors}) == 63
            and {key for key, row in planned.items() if row["split"] == "reference"} == {LONG, SHORT},
            "incorrect mirror or reference counts")
    require(Counter(row["kind"] for row in mirrors) == {"single": 36, "pair": 15, "switch": 12},
            "incorrect mirror categories")
    candidate_ids = {key for key, row in planned.items() if row["split"] in PRIORITY}
    require(candidate_ids == {row["mirror_id"] for row in mirrors}
            | {row["case"]["id"] for row in mirrors}, "formal pair coverage mismatch")
    for row in mirrors:
        partner = planned[row["mirror_id"]]
        require(np.all(row["u"] <= 0) and np.all(partner["u"] >= 0)
                and row["family_id"] == partner["family_id"]
                and np.array_equal(row["u"], -partner["u"]), "broken signed mirror")
        partner["mirror_id"] = row["case"]["id"]
    return planned


def finished(path):
    try:
        raw = path / "raw_star"
        state = read_json(raw / "gpu_execution.json")
        return (state.get("star_return_code") == 0
                and (state.get("state") == "GPU_CONFIRMED"
                     or state.get("failure_code") == "GPU_EXECUTION_UNCONFIRMED")
                and (raw / "flow_control_result.sim").stat().st_size > 1_000_000)
    except (OSError, ValueError):
        return False


def candidate_index(current):
    """Prefer the selected inventory result, unless current queue completed a case."""
    inventory_path = current / "inventory.json"
    inventory = read_json(inventory_path)
    planned_originals = {Path(row["case"]).resolve() for row in inventory}
    index = {Path(row["case"]).resolve(): [Path(row["complete_segment"])]
             if row["complete_segment"] else [] for row in inventory}
    for path in sorted((current / "cases").iterdir()):
        lineage = path / "collection_lineage.json"
        if lineage.is_file() and finished(path):
            original = Path(read_json(lineage)["original_case"]).resolve()
            require(original in planned_originals, f"unexpected current segment: {path}")
            index[original].append(path)
    return {key: list(dict.fromkeys(reversed(paths))) for key, paths in index.items()}


def revision_lineage(path, original, start):
    for name in ("collection_lineage.json", "watchdog_lineage.json"):
        if (path / name).is_file():
            row = read_json(path / name)
            require(Path(row["original_case"]).resolve() == original, "lineage points at another case")
            require(ticks(row["restart_time"]) == start, "lineage restart inconsistent")
            return row
    require(path.resolve() == original and start == ticks(START), "missing lineage")
    return {}


def segment(path, original, u, stop, visited):
    raw_dir = path / "raw_star"
    require(path.resolve() not in visited, "cycle in restart chain")
    visited.add(path.resolve())
    table = numeric_csv(raw_dir / "timeseries.csv")
    time = ticks(table["physical_time"])
    lo = int(time[0]) - ticks(START) - 1
    require(0 <= lo < stop <= len(u) and time[-1] >= ticks(START) + stop,
            "segment does not cover its declared interval")
    require(np.array_equal(time, np.arange(time[0], time[-1] + 1))
            and time[-1] <= ticks(START) + len(u)
            and np.allclose(table["solver_dt_s"], DT, rtol=0, atol=1e-10), "raw time gap, duplicate or bad dt")
    count = stop - lo
    raw_cmd = columns(table, COMMAND)[:count]
    actual = -columns(table, ACTUAL)[:count]
    force = columns(table, FORCE)
    cmd = u[lo:stop]
    error = np.abs(actual - cmd)
    require(np.allclose(raw_cmd, cmd, rtol=0, atol=TOL), "embedded command mismatch")
    require(np.all(error <= np.maximum(1e-5, np.abs(cmd) * 0.01)), "24-port actual flow mismatch")
    manifest_path = raw_dir / "case_manifest.yaml"
    if not manifest_path.is_file():
        manifest_path = raw_dir / "case_manifest.preflight.yaml"
    manifest = yaml.safe_load(manifest_path.read_text())
    star = manifest["star"]
    require(manifest["provenance"]["root_template_sha256"] == ROOT_HASH, "root template mismatch")
    star_path = Path(star["sim_file"])
    lineage = revision_lineage(path, original, int(time[0]) - 1)
    chain = []
    seams = []
    combined_actual, combined_force = actual, force[:count]
    if lo:
        checkpoint = Path(lineage["checkpoint"])
        parent = Path(lineage.get("checkpoint_source") or checkpoint.parents[2])
        require(star_path.resolve() == checkpoint.resolve(), "loaded checkpoint path mismatch")
        index_path = parent / "raw_star/checkpoints/checkpoint_index.csv"
        require(checkpoint.parent.resolve() == index_path.parent.resolve(), "checkpoint source mismatch")
        with index_path.open(newline="") as handle:
            entries = [row for row in csv.DictReader(handle) if row["file"] == checkpoint.name]
        require(len(entries) == 1 and ticks(float(entries[0]["physical_time"])) == time[0] - 1
                and abs(float(entries[0]["solver_dt_s"]) - DT) <= 1e-10
                and checkpoint.stat().st_size == int(entries[0]["size_bytes"]),
                "checkpoint index time/size mismatch")
        parent_actual, parent_force, chain, seams, parent_extra = segment(parent, original, u, lo, visited)
        combined_actual = np.concatenate([parent_actual, actual])
        combined_force = np.concatenate([parent_force, force[:count]])
        overlap = min(count, len(parent_extra))
        seams.append(dict(
            time_s=float((time[0] - 1) * DT), checkpoint=str(checkpoint),
            first_step_jump_n=np.abs(force[0] - parent_force[-1]).tolist(),
            overlap_steps=overlap,
            overlap_max_abs_n=(np.abs(force[:overlap] - parent_extra[:overlap]).max(axis=0).tolist()
                               if overlap else None),
        ))
    else:
        require(star["sim_file_hash_sha256"] == SNAPSHOT_HASH, "initial 0.6 s snapshot hash mismatch")
    chain.append(dict(path=str(path.resolve()), csv_sha256=digest(raw_dir / "timeseries.csv"),
                      start_s=float((time[0] - 1) * DT), used_end_s=float((ticks(START) + stop) * DT),
                      loaded_sim_sha256=star["sim_file_hash_sha256"],
                      configured_force_direction=manifest["coordinates"]["lift_force_direction"]))
    return combined_actual, combined_force, chain, seams, force[count:]


def audit_terminal(path, original, u):
    actual, force, chain, seams, extra = segment(path, original, u, len(u), set())
    require(len(extra) == 0, "final segment exceeds plan")
    raw = path / "raw_star"
    active = u != 0
    transitions = np.diff(np.vstack([np.zeros((1, 24)), u]), axis=0) != 0
    monitor_error = None
    monitor_failure = None
    try:
        monitor = numeric_csv(raw / "FZ_image.csv")
        zones = [name[3:] for name in LOAD_COLUMNS]
        observed = columns(monitor, [f"{zone} Monitor: {zone} Monitor (N)" for zone in zones])
        after_snapshot = monitor["Time"] > START + TOL
        monitored = ticks(monitor["Time"][after_snapshot])
        target = np.arange(ticks(START) + 1, ticks(START) + 1 + len(u))
        require(np.array_equal(monitored, target), "six-zone monitor coverage mismatch")
        monitor_error = np.abs(force - observed[after_snapshot]).max(axis=0)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        monitor_failure = str(exc) or type(exc).__name__
    quality = dict(
        segments=chain, seams=seams,
        max_active_relative_flow_error=float(np.max(np.abs(actual[active] / u[active] - 1), initial=0)),
        max_off_flow_kg_s=float(np.max(np.abs(actual[~active]), initial=0)),
        changed_port_step_count=int(transitions.sum()),
        aligned_boundary_delay_steps=0,
        monitor_max_abs_n=monitor_error.tolist() if monitor_error is not None else None,
        monitor_failure=monitor_failure,
        force_monitor_match=bool(monitor_error is not None and np.all(monitor_error <= 1e-6)),
        direction_contract_match=all(s["configured_force_direction"] == [0, 0, 1] for s in chain),
        raw_steps=len(u),
    )
    return actual, force, quality


def prefix_masks(planned, data):
    """One loss owner per identical signed command history, in split order."""
    owners = []
    masks = {}
    for key in sorted(data, key=lambda key: (PRIORITY.get(planned[key]["split"], 3),
                                              planned[key]["index"])):
        row = planned[key]
        if row["split"] not in PRIORITY:
            continue
        u = row["u"][:, JET_INDEX]
        shared = 0
        for previous in owners:
            n = min(len(previous), len(u))
            unequal = np.flatnonzero(np.any(previous[:n] != u[:n], axis=1))
            shared = max(shared, int(unequal[0]) if len(unequal) else n)
        masks[key] = np.arange(len(u)) >= shared
        owners.append(u)
    return masks


def case_arrays(u, actual, force, reference, mask):
    start = (ticks(START) + np.arange(len(u))) * DT
    return dict(t_start_s=start, t_end_s=start + DT, u_cmd_kg_s=u[:, JET_INDEX],
                u_actual_kg_s=actual[:, JET_INDEX], fz_n=force, reference_fz_n=reference,
                delta_fz_n=force - reference, loss_mask=mask)


def coarsen(native):
    n = len(native["t_end_s"])
    require(n % 10 == 0, "partial 1 ms bin")
    u = native["u_cmd_kg_s"].reshape(-1, 10, 6)
    require(np.all(u == u[:, :1]), "command changes within a 1 ms transition")
    coarse = {name: array[9::10] for name, array in native.items()}
    coarse["t_start_s"] = native["t_start_s"][::10]
    coarse["u_actual_kg_s"] = native["u_actual_kg_s"].reshape(-1, 10, 6).mean(axis=1)
    return coarse


def edge_peaks(native, coarse):
    """Compare absolute delta peaks per channel in the first 5 ms after each edge."""
    u = native["u_cmd_kg_s"]
    edges = np.flatnonzero(np.any(np.diff(np.vstack([np.zeros((1, 6)), u]), axis=0), axis=1))
    results = []
    for edge in edges:
        lo = native["t_start_s"][edge]
        hi = lo + 0.005
        values = {}
        peak_times = {}
        for name, rows in (("native", native), ("1ms", coarse)):
            select = ((rows["t_end_s"] > lo + TOL) & (rows["t_end_s"] <= hi + TOL)
                      & rows["loss_mask"])
            amplitude = np.abs(rows["delta_fz_n"][select])
            if len(amplitude):
                values[name] = amplitude.max(axis=0)
                peak_times[name] = rows["t_end_s"][select][amplitude.argmax(axis=0)]
        if len(values) != 2:
            continue
        peak, coarse_peak = values["native"], values["1ms"]
        results.append(dict(edge_s=float(lo), native_peak_n=peak.tolist(),
                            coarse_peak_n=coarse_peak.tolist(),
                            peak_loss_n=(peak - coarse_peak).tolist(),
                            peak_time_shift_ms=((peak_times["1ms"] - peak_times["native"]) * 1000).tolist()))
    return results


def coverage(planned, keys):
    output = {}
    for split in ("train", "development", "sealed", "reference", "diagnostic"):
        cases = [planned[key] for key in keys if planned[key]["split"] == split]
        events = [event for row in cases for event in row["case"]["events"]]
        output[split] = dict(
            cases=len(cases), families=len({row["family_id"] for row in cases}),
            action_types=dict(Counter(row["kind"] for row in cases)),
            jets=sorted({f"J{int(j):02d}" for _, _, ports in events for j in ports}),
            signed_levels_kg_s=sorted({q for _, _, ports in events for q in ports.values()}),
            widths_ms=sorted({round(1000 * (end - start)) for start, end, _ in events}),
            simultaneous_jet_counts=sorted({len(ports) for _, _, ports in events}),
            ordered_switches=sorted({row["family_id"] for row in cases if row["kind"] == "switch"}),
            switch_gaps_ms=sorted({
                round(1000 * (second[0] - first[1]))
                for row in cases if row["kind"] == "switch"
                for first, second in zip(row["case"]["events"], row["case"]["events"][1:])
            }),
        )
    return output


def audit_plan(planned, candidates):
    data = {}
    audit = {}
    for key, row in planned.items():
        original = Path(row["case"]["case"]).resolve()
        attempts = candidates[original]
        for terminal in attempts:
            if not finished(terminal):
                continue
            try:
                actual, force, quality = audit_terminal(terminal, original, row["u"])
            except (OSError, ValueError, KeyError, IndexError, StopIteration) as exc:
                audit[key] = dict(state="terminal_present_audit_failed", terminal=str(terminal),
                                  error=str(exc), raw_steps=0)
                continue
            audit[key] = dict(state="raw_complete", terminal=str(terminal), **quality)
            data[key] = (actual, force)
            break
        if key not in audit:
            audit[key] = dict(state="planned_only", raw_steps=0)
    return data, audit


def reference_audit(data, planned, audit):
    if LONG not in data or SHORT not in data:
        return dict(usable_for_provisional=False, reason="both all-off cases required")
    short = data[SHORT][1]
    diff = data[LONG][1][:len(short)] - short
    required = max(len(row["u"]) for row in planned.values() if row["split"] in PRIORITY)
    checks = all(audit[key]["force_monitor_match"] and audit[key]["direction_contract_match"]
                 for key in (SHORT, LONG))
    return dict(
        usable_for_provisional=checks and len(data[LONG][1]) >= required,
        reference_case=LONG, short_replay_case=SHORT,
        start_s=START, end_s=float(START + len(data[LONG][1]) * DT),
        planned_action_max_s=float(START + required * DT),
        overlap_steps=len(short), overlap_max_abs_n=np.max(np.abs(diff), axis=0).tolist(),
        overlap_rmse_n=np.sqrt(np.mean(diff**2, axis=0)).tolist(),
    )


def write_artifacts(out, planned, data, audit, training_path, queue_path, current):
    reference = reference_audit(data, planned, audit)
    diagnostic = [key for key in data if planned[key]["split"] == "diagnostic"]
    duplicates = {}
    for key in diagnostic:
        for other, row in planned.items():
            if row["split"] not in PRIORITY or not np.array_equal(planned[key]["u"], row["u"]):
                continue
            comparison = dict(formal_case=other)
            if other in data:
                diff = data[key][1] - data[other][1]
                comparison["force_max_abs_n"] = np.max(np.abs(diff), axis=0).tolist()
            duplicates[key] = comparison
    reference_digest = None
    if reference["usable_for_provisional"]:
        force = data[LONG][1]
        time = (ticks(START) + np.arange(1, len(force) + 1)) * DT
        reference_path = out / "reference_fz.csv"
        np.savetxt(reference_path, np.column_stack([time, force]), delimiter=",",
                   header=",".join(("physical_time", *LOAD_COLUMNS)), comments="")
        reference_digest = digest(reference_path)
    provisional = {
        key: value for key, value in data.items() if planned[key]["split"] in PRIORITY
        and audit[key]["force_monitor_match"] and audit[key]["direction_contract_match"]
        and reference["usable_for_provisional"]
    }
    masks = prefix_masks(planned, provisional)
    train_peaks = {}
    manifest = []
    splits = []
    for key, row in planned.items():
        case = row["case"]
        record = {name: row[name] for name in ("index", "kind", "split", "family_id", "family_split", "mirror_id")}
        record.update(case_id=key, source_case=case["case"], planned_start_s=case["start"],
                      planned_end_s=case["end"], planned_steps=len(row["u"]),
                      raw_state=audit[key]["state"], raw_steps=audit[key]["raw_steps"],
                      terminal=audit[key].get("terminal", ""), scientific_status="pending",
                      prefix_masked_steps="", scored_steps="", npz_native="", npz_native_sha256="",
                      npz_1ms="", npz_1ms_sha256="")
        if key in masks:
            mask = masks[key]
            record.update(prefix_masked_steps=int((~mask).sum()), scored_steps=int(mask.sum()))
            if row["split"] in ("train", "development"):
                actual, force = provisional[key]
                native = case_arrays(row["u"], actual, force, data[LONG][1][:len(force)], mask)
                coarse = coarsen(native)
                if row["split"] == "train":
                    train_peaks[key] = edge_peaks(native, coarse)
                for name, arrays in (("npz_native", native), ("npz_1ms", coarse)):
                    relative = Path(row["split"]) / (key + (".npz" if name == "npz_native" else "_1ms.npz"))
                    path = out / relative
                    path.parent.mkdir(exist_ok=True)
                    np.savez_compressed(path, **arrays)
                    record[name] = str(relative)
                    record[name + "_sha256"] = digest(path)
                record["scientific_status"] = "provisional_development_only"
        manifest.append(record)
        splits.append({name: record[name] for name in SPLIT_FIELDS})
    write_csv(out / "dataset_manifest.csv", manifest)
    split_path = out / SPLIT_MANIFEST
    write_csv(split_path, splits)
    split_sha256 = digest(split_path)
    _validate_split_manifests(out, split_sha256)
    write_json(out / "quality_report.json", dict(
        plan_file=str(training_path), plan_sha256=digest(training_path),
        queue_file=str(queue_path), queue_sha256=digest(queue_path),
        collection=str(current), planned_cases=len(planned),
        planned_steps=sum(len(row["u"]) for row in planned.values()),
        raw_complete_cases=len(data), raw_complete_steps=sum(audit[key]["raw_steps"] for key in data),
        scientific_released_cases=0, raw_complete_diagnostics=diagnostic,
        diagnostic_duplicates=duplicates,
        reference=reference, planned_coverage=coverage(planned, planned),
        raw_complete_coverage=coverage(planned, data), provisional_coverage=coverage(
            planned, [row["case_id"] for row in manifest if row["npz_native"]]),
        cases=audit,
    ))
    write_json(out / "training_1ms_edge_peaks.json", train_peaks)
    write_json(out / "data_contract.json", dict(
        schema_version=SCHEMA, dataset_version=out.name,
        split_manifest_file=SPLIT_MANIFEST, split_manifest_sha256=split_sha256,
        status="provisional_development" if any(row["npz_native"] for row in manifest) else "audit_pending",
        initial_time_s=START, initial_snapshot_sha256=SNAPSHOT_HASH, root_template_sha256=ROOT_HASH,
        native_dt_s=DT, available_dt_s=[DT, 0.001],
        recommended_dt_s=DT,
        input_columns=[f"J{jet:02d}" for jet in JETS], output_columns=list(LOAD_COLUMNS),
        input_units="kg/s", output_units="N",
        input_sign="positive blowing, negative suction", star_actual_to_command_sign=-1,
        force_direction="B01 mapping and case manifest: Laboratory +Z; native report parts and vector pending review",
        target="delta_fz_n = fz_n - reference_fz_n at identical physical time",
        reference=LONG,
        reference_file="reference_fz.csv" if reference_digest else None,
        reference_sha256=reference_digest,
        transition="u[k] applies over [t_start_s[k],t_end_s[k]); target sampled at t_end_s[k]",
        data_format="NPZ fields: t_start_s,t_end_s,u_cmd_kg_s,u_actual_kg_s,fz_n,reference_fz_n,delta_fz_n,loss_mask",
        mask_policy="Keep each full causal history; loss_mask counts identical signed command histories once. "
                    "Priority train then development then sealed, then original queue index. "
                    "Mask must also apply to scaling output stats and reported metrics.",
        independent_initial_states=1, training_loader="flow_control.taskb_ssnn_data.load_cases",
        reference_loader="flow_control.taskb_ssnn_data.load_reference",
        sealed_payload_exported=False, rl_ready=False, cfd_replacement_accepted=False,
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-plan", type=Path, required=True)
    parser.add_argument("--queue-plan", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    artifacts = (Path(__file__).resolve().parents[2] / "artifacts").resolve()
    require(out.parent == artifacts and out.name.startswith("taskB_ssnn_data_"),
            "output must be a new taskB_ssnn_data_ directory under artifacts")
    training_path, queue_path = args.training_plan.resolve(), args.queue_plan.resolve()
    current = args.collection.resolve()
    planned = read_plan(training_path, queue_path)
    candidates = candidate_index(current)
    require(set(candidates) == {Path(row["case"]["case"]).resolve() for row in planned.values()},
            "collection inventory does not match planned queue")
    data, audit = audit_plan(planned, candidates)
    out.mkdir(exist_ok=False)
    write_artifacts(out, planned, data, audit, training_path, queue_path, current)
    print(out)


if __name__ == "__main__":
    main()
