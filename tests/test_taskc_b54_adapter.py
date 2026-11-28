import copy
import json
import numpy as np
import pytest
from flow_control.taskc.b54_adapter import load_b54
from flow_control.taskc.metrics import JETS, FORCES


def payload():
    rng=np.random.default_rng(123)
    ins=[f'actual_massflow_{j:02d}' for j in JETS]; outs=[f'delta_{f}' for f in FORCES]
    return dict(model_type='scaled_multioutput_ARX_ridge',
        baseline='B53 reference_time_aligned: delta = Fz(t) - Fz_nojet_reference(t)', effective_dt_s=.001,
        arx=dict(input_names=ins,output_names=outs,input_lags=3,output_lags=2,include_current_input=False,
            feature_names=['intercept']+[f'{f}(t-{k})' for k in range(1,3) for f in outs]+[f'{f}(t-{k})' for k in range(1,4) for f in ins],
            coefficients=rng.normal(0,.05,(31,6)).tolist()),
        scaling=dict(input_mean=[1,2,3,4,5,6],input_scale=[2,3,4,5,6,7],
                     output_mean=[10,20,30,40,50,60],output_scale=[7,6,5,4,3,2]))


def test_unscaling_and_delay_match_standardized_recurrence(tmp_path):
    p=payload(); path=tmp_path/'model.json'; path.write_text(json.dumps(p)); m,_=load_b54(path)
    rng=np.random.default_rng(7)
    u=rng.uniform(0,3,(100,6)); truth=rng.normal(20,4,(100,6))
    actual=truth.copy(); expected=truth.copy(); s=p['scaling']
    for t in range(3,100):
        features=[1.]
        for k in (1,2): features.extend((expected[t-k]-s['output_mean'])/np.array(s['output_scale']))
        for k in (1,2,3): features.extend((u[t-k]-s['input_mean'])/np.array(s['input_scale']))
        expected[t]=np.array(features)@np.array(p['arx']['coefficients'])*s['output_scale']+s['output_mean']
        actual[t]=m.bias+sum(m.A[k-1]@actual[t-k] for k in (1,2))+sum(m.B[k-1]@u[t-k] for k in (1,2,3))
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)


@pytest.mark.parametrize('mutation', ['delay','order','scale','baseline','feature'])
def test_reject_unsupported_contract(tmp_path, mutation):
    p=copy.deepcopy(payload())
    if mutation=='delay': p['arx']['include_current_input']=True
    if mutation=='order': p['arx']['input_names'].reverse()
    if mutation=='scale': p['scaling']['input_scale'][0]=0
    if mutation=='baseline': p['baseline']='constant baseline'
    if mutation=='feature': p['arx']['feature_names'][1]='wrong'
    path=tmp_path/'model.json';path.write_text(json.dumps(p))
    with pytest.raises(ValueError): load_b54(path)
