"""Read Task B command-to-lift trajectories for SS-NN development."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from starccm.control.control_spec import LOAD_COLUMNS

SCHEMA = "taskb_ssnn_data_v2"
LEGACY_SCHEMA = "taskb_ssnn_data_v1"
SPLIT_MANIFEST = "split_manifest.csv"
SPLIT_FIELDS = (
    "case_id", "family_id", "family_split", "split", "mirror_id", "kind",
    "prefix_masked_steps", "scored_steps",
)
MODEL_SPLITS = {"train", "development", "sealed"}
JETS = (2, 3, 9, 11, 17, 19)
START = 0.6
DT = 0.0001
ARRAYS = (
    "t_start_s", "t_end_s", "u_cmd_kg_s", "u_actual_kg_s",
    "fz_n", "reference_fz_n", "delta_fz_n", "loss_mask",
)


def _manifest_rows(path: Path, payload: bytes) -> dict[str, dict[str, str]]:
    with io.StringIO(payload.decode("utf-8"), newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        header = reader.fieldnames or []
        if len(set(header)) != len(header) or not set(SPLIT_FIELDS).issubset(header):
            raise ValueError(f"{path.name}: missing or duplicate split columns")
        cases = {}
        for row in reader:
            case_id = row["case_id"]
            if None in row or None in row.values() or not case_id or case_id in cases:
                raise ValueError(f"{path.name}: malformed row or duplicate case_id {case_id!r}")
            cases[case_id] = row
    if not cases:
        raise ValueError(f"{path.name}: empty manifest")
    return cases


def _validate_split_manifests(root: Path, expected_sha256: str) -> list[dict[str, str]]:
    split_path = root / SPLIT_MANIFEST
    split_bytes = split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != expected_sha256:
        raise ValueError(f"{SPLIT_MANIFEST}: SHA-256 mismatch")
    dataset_path = root / "dataset_manifest.csv"
    dataset = _manifest_rows(dataset_path, dataset_path.read_bytes())
    splits = _manifest_rows(split_path, split_bytes)
    if dataset.keys() != splits.keys():
        raise ValueError("dataset_manifest.csv and split_manifest.csv have different case_id sets")

    families = {}
    for case_id, row in splits.items():
        for field in SPLIT_FIELDS[1:]:
            if dataset[case_id][field] != row[field]:
                raise ValueError(f"{case_id}: manifests disagree on {field}")
        split, family = row["split"], row["family_id"]
        if not family or split not in MODEL_SPLITS | {"reference", "diagnostic"}:
            raise ValueError(f"{case_id}: invalid split or family_id")
        if split not in MODEL_SPLITS:
            if row["mirror_id"]:
                raise ValueError(f"{case_id}: reference or diagnostic has a formal mirror")
            continue
        if row["family_split"] != split or families.setdefault(family, split) != split:
            raise ValueError(f"{case_id}: inconsistent or cross-split family {family}")
        mirror_id = row["mirror_id"]
        mirror = splits.get(mirror_id)
        if (mirror is None or mirror_id == case_id or mirror["mirror_id"] != case_id
                or mirror["split"] != split or mirror["family_id"] != family):
            raise ValueError(f"{case_id}: invalid or cross-split mirror {mirror_id!r}")
    return list(dataset.values())


def _split_fingerprint(contract: dict) -> str:
    fingerprint = contract.get("split_manifest_sha256")
    if (contract.get("schema_version") != SCHEMA
            or contract.get("split_manifest_file") != SPLIT_MANIFEST
            or not isinstance(fingerprint, str) or not fingerprint):
        raise ValueError("dataset contract has no supported split manifest fingerprint")
    return fingerprint


def validate_split_manifest(directory: str | Path) -> list[dict[str, str]]:
    """Validate the v2 contract and both public manifests without opening trajectories."""
    root = Path(directory).resolve()
    contract = json.loads((root / "data_contract.json").read_text())
    return _validate_split_manifests(root, _split_fingerprint(contract))


def load_reference(directory: str | Path, *, dt_s: float = DT):
    """Return physical times and the six all-off force channels at those times."""
    root = Path(directory).resolve()
    contract = json.loads((root / "data_contract.json").read_text())
    if contract["schema_version"] not in (SCHEMA, LEGACY_SCHEMA) or dt_s not in contract["available_dt_s"]:
        raise ValueError("unsupported reference schema or time step")
    path = root / "reference_fz.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != contract["reference_sha256"]:
        raise ValueError("reference digest mismatch")
    reference = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    stride = 1 if dt_s == DT else 10
    return reference[stride - 1::stride, 0], reference[stride - 1::stride, 1:]


def load_cases(directory: str | Path, split: str, *, dt_s: float = DT,
               allow_provisional: bool = False):
    """Yield whole train/development cases without opening sealed trajectories.

    Keep masked rows in the rollout. Apply loss_mask to loss and summary metrics.
    """
    if split not in ("train", "development"):
        raise ValueError("training loader accepts train/development only")
    if dt_s not in (DT, 0.001):
        raise ValueError("unsupported dt_s")
    root = Path(directory).resolve()
    contract = json.loads((root / "data_contract.json").read_text())
    if contract["schema_version"] not in (SCHEMA, LEGACY_SCHEMA):
        raise ValueError("unsupported dataset schema")
    if contract["status"] != "released" and not (
        allow_provisional and contract["status"] == "provisional_development"
    ):
        raise ValueError("dataset has not been released")
    if dt_s not in contract["available_dt_s"]:
        raise ValueError("requested time step is unavailable")
    if contract["schema_version"] == SCHEMA:
        rows = _validate_split_manifests(root, _split_fingerprint(contract))
    else:
        with (root / "dataset_manifest.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    path_key = "npz_native" if dt_s == DT else "npz_1ms"
    required_status = ("released" if contract["status"] == "released"
                       else "provisional_development_only")
    for row in rows:
        if row["split"] != split or not row[path_key]:
            continue
        if row["scientific_status"] != required_status:
            raise ValueError(f"trajectory status mismatch: {row['case_id']}")
        path = (root / row[path_key]).resolve()
        if path.parent != root / split:
            raise ValueError("trajectory path is outside requested split")
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[path_key + "_sha256"]:
            raise ValueError(f"trajectory digest mismatch: {row['case_id']}")
        with np.load(path, allow_pickle=False) as payload:
            arrays = {key: payload[key] for key in ARRAYS}
        yield dict(case_id=row["case_id"], family_id=row["family_id"], **arrays)
