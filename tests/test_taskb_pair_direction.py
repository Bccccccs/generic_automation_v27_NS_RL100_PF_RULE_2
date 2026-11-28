import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow_control.cli.taskb_pair_direction import waveforms, scores
from flow_control.rom.taskb_pair_direction import encode, InteractionNet, ResidualGP
from test_taskb_spatial_refine import small_model


def test_pair_residual_is_causal_and_symmetric_in_edge_representation():
    anchor = small_model()
    u = np.zeros((210, 24))
    u[5:65, 1] = -1.43
    u[80:150, 8] = 1.43
    feature = encode(anchor, u)
    torch.manual_seed(29)
    net = InteractionNet(feature.edge.shape[-1])
    with torch.no_grad():
        net.layers[-1].weight.normal_(0., .03)
    heads = {'direction29':net}
    full = waveforms(feature, heads)['direction29']
    np.testing.assert_array_equal(full[:80], feature.additive[:80])
    for t in [30, 75, 95, 170]:
        pred = waveforms(encode(anchor, u[:t]), heads)['direction29']
        np.testing.assert_allclose(pred, full[:t], atol=5e-4, rtol=1e-6)
    feature.edge = feature.edge[:, ::-1].copy()
    np.testing.assert_array_equal(waveforms(feature, heads)['direction29'], full)
    u[180:200, 8] = .715
    with pytest.raises(ValueError):
        encode(anchor,u)


def test_decision_withholds_a_borderline_reduction():
    anchor = small_model()
    u = np.zeros((200,24))
    u[:120,1] = 1.43
    u[20:100,8] = 1.43
    e = encode(anchor,u)
    bg = np.tile(np.linspace(-200,200,200)[:,None],(1,6))
    x = np.zeros((3,18))
    gp = ResidualGP.fit(x,np.zeros(3))
    waves = {name:-bg/2 for name in ['additive','direction29','direction17']}
    _, no = scores(e,waves,gp,2000,bg)
    _, yes = scores(e,waves,gp,0,bg)
    assert not no and yes


def test_pre_second_history_ignores_all_later_reference_and_preserves_prefix():
    from flow_control.rom.taskb_pair_history import condition
    u=np.zeros((1700,24))
    u[:600,1]=1.43
    u[1100:1350,8]=-1.43
    anchor=small_model()
    e=encode(anchor,u)
    off=np.random.default_rng(7).normal(size=(len(u),6))
    result=condition(e,u,off,use_history=True)
    np.testing.assert_array_equal(result.edge[:1100,:,-19:],0)
    assert np.any(result.edge[1100:,:,-19:])
    changed=off.copy()
    changed[1100:]+=10000
    np.testing.assert_array_equal(condition(e,u,changed,use_history=True).edge,result.edge)
    cut=1200
    partial=condition(encode(anchor,u[:cut]),u[:cut],off[:cut],use_history=True)
    np.testing.assert_allclose(partial.edge,result.edge[:cut],atol=1.e-5)
