"""Regression checks for A's public Task B split metadata."""
import csv
import hashlib
import json

import numpy as np
import pytest

from flow_control.cli.taskb_ssnn_data import write_artifacts
from flow_control.taskb_ssnn_data import (
    SCHEMA, SPLIT_FIELDS, SPLIT_MANIFEST, load_cases, validate_split_manifest,
)


def make_rows():
    rows = []
    for split in ("train", "development", "sealed"):
        for sign, other in (("plus", "minus"), ("minus", "plus")):
            rows.append(dict(case_id=f"{split}_{sign}", family_id=f"{split}_family",
                             family_split=split, split=split, mirror_id=f"{split}_{other}",
                             kind="single", prefix_masked_steps="0", scored_steps="4000"))
    rows.append(dict(case_id="diagnostic", family_id="train_family", family_split="train",
                     split="diagnostic", mirror_id="", kind="single",
                     prefix_masked_steps="", scored_steps=""))
    return rows


def write_manifests(root, split, dataset=None):
    if dataset is None:
        dataset = split
    for name, rows in ((SPLIT_MANIFEST, split), ("dataset_manifest.csv", dataset)):
        with (root / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SPLIT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    fingerprint = hashlib.sha256((root / SPLIT_MANIFEST).read_bytes()).hexdigest()
    (root / "data_contract.json").write_text(json.dumps(dict(
        schema_version=SCHEMA, split_manifest_file=SPLIT_MANIFEST, split_manifest_sha256=fingerprint,
        status="provisional_development", available_dt_s=[0.0001],
    )))


def test_valid_manifests_need_only_public_metadata(tmp_path):
    split = make_rows()
    dataset = split[::-1]
    write_manifests(tmp_path, split, dataset)
    assert validate_split_manifest(tmp_path) == dataset


def test_switching_to_another_split_file_breaks_the_contract(tmp_path):
    split = make_rows()
    write_manifests(tmp_path, split)
    # Another byte version of the CSV has the same row contents.
    path = tmp_path / SPLIT_MANIFEST
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_split_manifest(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        next(load_cases(tmp_path, "train", allow_provisional=True))


@pytest.mark.parametrize("field,value", [
    ("family_id", "wrong-family"), ("split", "sealed"), ("prefix_masked_steps", "17"),
    ("mirror_id", "sealed_plus"),
])
def test_paired_manifests_must_agree_even_with_valid_split_hash(tmp_path, field, value):
    split = make_rows()
    dataset = make_rows()
    dataset[0][field] = value
    write_manifests(tmp_path, split, dataset)
    with pytest.raises(ValueError, match=f"disagree on {field}"):
        validate_split_manifest(tmp_path)


@pytest.mark.parametrize("operation,message", [
    ("missing", "different case_id sets"), ("duplicate", "duplicate case_id"),
    ("cross_family", "cross-split family"), ("cross_mirror", "cross-split mirror"),
    ("missing_mirror", "invalid or cross-split mirror"),
])
def test_bad_split_structure_rejected_with_matching_csvs_when_applicable(tmp_path, operation, message):
    rows = make_rows()
    dataset = None
    if operation == "missing":
        dataset = rows[1:]
    elif operation == "duplicate":
        rows.append(rows[0])
    elif operation == "cross_family":
        for row in rows[2:4]:
            row["family_id"] = "train_family"
    elif operation == "cross_mirror":
        rows[0]["mirror_id"] = rows[2]["case_id"]
        rows[2]["mirror_id"] = rows[0]["case_id"]
    else:
        rows[0]["mirror_id"] = ""
    write_manifests(tmp_path, rows, dataset)
    with pytest.raises(ValueError, match=message):
        validate_split_manifest(tmp_path)


def test_builder_records_exact_split_file_hash(tmp_path):
    source = tmp_path / "plan.json"
    source.write_text("{}")
    planned = {}
    for index, row in enumerate(make_rows(), 1):
        key = row["case_id"]
        planned[key] = dict(row, index=index, u=np.zeros((1, 24)),
                            case=dict(case=str(tmp_path / key), start=0.6, end=0.6001, events=[]))
    audit = {key: dict(state="planned_only", raw_steps=0) for key in planned}
    write_artifacts(tmp_path, planned, {}, audit, source, source, tmp_path)
    contract = json.loads((tmp_path / "data_contract.json").read_text())
    assert contract["split_manifest_file"] == SPLIT_MANIFEST
    assert contract["split_manifest_sha256"] == hashlib.sha256(
        (tmp_path / SPLIT_MANIFEST).read_bytes()).hexdigest()
    assert len(validate_split_manifest(tmp_path)) == len(planned)
