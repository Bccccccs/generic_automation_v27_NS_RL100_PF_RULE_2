import numpy as np
import pytest

pytest.importorskip("torch")
from flow_control.cli import taskc_long_variable_flow_eval as ev


def test_validate_mid_level_single_and_reject_changed_pair():
    catalogue = np.zeros((2,24))
    catalogue[1,:2] = [.715,-.715]
    command = np.zeros(24)
    command[20] = -.92
    np.testing.assert_array_equal(ev.validate_command(command,catalogue,"continuous"),command)
    with pytest.raises(ValueError,match="原档位"):
        ev.validate_command(command,catalogue,"discrete")
    command[0] = .715
    with pytest.raises(ValueError,match="双口"):
        ev.validate_command(command,catalogue,"continuous")
    ev.validate_command(catalogue[1],catalogue,"continuous")


def test_hold_statistics_distinguish_exact_flow_from_continuous_activation():
    q = np.zeros((103,24))
    q[:80,9] = -.913
    q[80:100,9] = -.715
    row = ev.flow_stats(q)
    assert row["intermediate_slots"]==80
    assert row["max_same_level_slots"]==80
    assert row["port_max_active_slots"][9]==100
    assert row["blowing_kg"]==0 and row["suction_kg"]==pytest.approx(8.734)
