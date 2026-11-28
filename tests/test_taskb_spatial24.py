import csv
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")

from flow_control.cli.taskb_spatial24 import INPUTS, schedule
from flow_control.rom.taskb_spatial24 import SpatialNetwork, SpatialROM
from flow_control.rom.taskb_spatial_geometry import read_geometry
from flow_control.rom.taskb_ssnn_data import FORCES, JETS, SOLVER_DT


def geometry_fixture(tmp_path):
    mapping = Path(__file__).resolve().parents[1] / "configs/mappings/B02_report_mapping.csv"
    with mapping.open() as stream:
        rows = {r["unified_column_name"]: r for r in csv.DictReader(stream)}
    boundaries, reports = [], []
    for zone, output in enumerate(FORCES):
        parts = rows[output]["integrated_surfaces"].split(",")
        reports.append(dict(name=output[3:], parts=["body." + p for p in parts], getDirection="[0,0,1]"))
        for idx, patch in enumerate(parts):
            xyz = [float(4 * (zone // 2) + idx // 2), (-1) ** (1 + zone % 2) * (1 + .2 * (idx % 2)), .1 * idx]
            for name in (patch, patch.replace("JET", "J")):
                boundaries.append(dict(name="CAD.Body." + name, centroid_m=xyz, area_m2=.02,
                                       mean_face_normal=[0., 0., 1.]))
    raw = dict(regions=[dict(name="区域", boundaries=boundaries)], reports=reports)
    inspection = tmp_path / "geometry.yaml"
    inspection.write_text(yaml.safe_dump(raw, allow_unicode=True))
    return raw, inspection, mapping


def test_measured_geometry_accepts_fully_qualified_names_and_distinguishes_openings_from_patches(tmp_path):
    _, path, mapping = geometry_fixture(tmp_path)
    features, info = read_geometry(path, mapping)
    assert features.shape == (24, 10)
    assert set(info["surface_names"]) == {f"{p}{j:02}" for p in ("J", "JET") for j in range(1,25)}
    np.testing.assert_array_equal(np.bincount(info["region_index"]), np.full(6,4))


@pytest.mark.parametrize("defect", ["duplicate", "missing", "wrong_direction", "wrong_zone"])
def test_reject_ambiguous_or_inconsistent_geometry(tmp_path, defect):
    raw, path, mapping = geometry_fixture(tmp_path)
    boundaries = raw["regions"][0]["boundaries"]
    if defect == "duplicate":
        boundaries.append(dict(boundaries[0], name=boundaries[0]["name"].replace("CAD", "Copy")))
    elif defect == "missing":
        boundaries.pop()
    elif defect == "wrong_direction":
        raw["reports"][0]["getDirection"] = "[0,0,-1]"
    else:
        raw["reports"][0]["parts"][0] = raw["reports"][1]["parts"][0]
    path.write_text(yaml.safe_dump(raw, allow_unicode=True))
    with pytest.raises(ValueError):
        read_geometry(path, mapping)


def tiny_model(tmp_path):
    _, path, mapping = geometry_fixture(tmp_path)
    features, info = read_geometry(path, mapping)
    bank = {}
    for idx, jet in enumerate(JETS):
        for sign in (-1, 1):
            pattern = jet * sign * np.arange(1,7)[None, :]
            bank[(idx, sign)] = {1.43: (np.repeat(pattern, 4, axis=0), {4: np.repeat(pattern, 8, axis=0) / 2})}
    network = SpatialNetwork()
    with torch.no_grad():
        network.memory[-1].bias.fill_(.5)
    return SpatialROM(features, info["region_index"], JETS, bank, network)


def test_each_physical_input_can_reach_all_six_outputs_and_round_trip(tmp_path):
    model = tiny_model(tmp_path)
    packet = tmp_path / "model.pt"
    model.save(packet)
    reloaded = SpatialROM.load(packet)
    for idx in range(24):
        for sign in (-1, 1):
            u = np.zeros((16,24))
            u[2:6,idx] = 1.43 * sign
            pred, additive = model.predict(u)
            assert pred.shape == (len(u),6)
            assert np.all(sign * pred[3] > 0)
            np.testing.assert_array_equal(pred, additive)
            np.testing.assert_array_equal(pred, reloaded.predict(u)[0])
        keys, weights = model.routes(idx+1)
        assert weights.sum() == pytest.approx(1)
        if idx+1 in JETS:
            assert keys == [(idx+1,0)]
    np.testing.assert_array_equal(model.predict(np.zeros((16,24)))[0], np.zeros((16,6)))
    with pytest.raises(ValueError):
        model.predict(np.zeros((16,6)))


def test_mixed_sign_additivity_and_same_sign_cross_port_memory_are_causal(tmp_path):
    model = tiny_model(tmp_path)
    u = np.zeros((70,24))
    u[2:22,3] = 1.43
    u[29:43,9] = -1.43
    np.testing.assert_array_equal(*model.predict(u))
    u[29:43,9] *= -1
    full, additive = model.predict(u)
    np.testing.assert_array_equal(full[:29],additive[:29])
    assert np.max(np.abs(full[29:] - additive[29:])) > 0
    for cut in (1, 15, 22, 29, 34, 50):
        np.testing.assert_allclose(full[:cut], model.predict(u[:cut])[0], rtol=0, atol=1e-9)


def test_schedule_preserves_last_port_and_rejects_discontinuous_clock(tmp_path):
    file = tmp_path / "input.csv"
    u = np.zeros((3,24))
    u[1,-1] = -1.43
    times = .6 + SOLVER_DT*np.arange(4)
    values = np.column_stack((times[:-1],times[1:],u))
    header = ",".join(("t_start","t_end",*INPUTS))
    np.savetxt(file, values, delimiter=",", header=header, comments="")
    t, actual = schedule(file)
    np.testing.assert_array_equal(actual,u)
    np.testing.assert_array_equal(t,times[1:])
    values[1,:2] += SOLVER_DT
    np.savetxt(file, values, delimiter=",", header=header, comments="")
    with pytest.raises(AssertionError):
        schedule(file)
