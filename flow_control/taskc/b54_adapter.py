"""将冻结 B54 标准化 ARX 转为 Task C 的物理单位递推，不重新训练。"""
import json
from pathlib import Path
import numpy as np
from .environment import LinearROM
from .metrics import FORCES, JETS, finite_array


def load_b54(path):
    payload = json.loads(Path(path).read_text())
    if payload.get('model_type') != 'scaled_multioutput_ARX_ridge':
        raise ValueError('仅支持冻结 scaled_multioutput_ARX_ridge')
    if payload.get('baseline') != 'B53 reference_time_aligned: delta = Fz(t) - Fz_nojet_reference(t)':
        raise ValueError('必须为时间配对参考的 ΔFz 模型')
    arx, scale = payload['arx'], payload['scaling']
    inputs = [f'actual_massflow_{j:02d}' for j in JETS]
    outputs = [f'delta_{f}' for f in FORCES]
    if arx['input_names'] != inputs or arx['output_names'] != outputs:
        raise ValueError('输入输出顺序不匹配')
    if arx['include_current_input'] is not False:
        raise ValueError('当前只支持不含当前步输入的 B54 延迟合同')
    na, nb = arx['output_lags'], arx['input_lags']
    if any(type(n) is not int or n < 1 for n in (na, nb)):
        raise ValueError('滞后阶数无效')
    names = ['intercept'] + [f'{f}(t-{k})' for k in range(1, na+1) for f in outputs]
    names += [f'{f}(t-{k})' for k in range(1, nb+1) for f in inputs]
    if arx['feature_names'] != names:
        raise ValueError('特征排列不匹配')
    coef = finite_array(arx['coefficients'], (1+6*na+6*nb, 6))
    um, us, ym, ys = [finite_array(scale[k], (6,)) for k in
                       ('input_mean', 'input_scale', 'output_mean', 'output_scale')]
    if np.any(us <= 0) or np.any(ys <= 0):
        raise ValueError('标准化尺度必须为正')
    A = coef[1:1+6*na].reshape(na, 6, 6).transpose(0, 2, 1) * ys[None,:,None] / ys[None,None,:]
    B = coef[1+6*na:].reshape(nb, 6, 6).transpose(0, 2, 1) * ys[None,:,None] / us[None,None,:]
    bias = ym + ys*coef[0] - A.sum(axis=0)@ym - B.sum(axis=0)@um
    return LinearROM(A, B, bias, payload['effective_dt_s']), payload
