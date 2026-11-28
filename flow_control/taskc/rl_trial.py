"""旧 B54 内的小预算离散 DQN 试训；仅使用冻结旧训练 Case。"""
import csv
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
import numpy as np
from .b54_adapter import load_b54
from .environment import ROMEnvironment, Reference, objective_cost
from .metrics import FORCES, JETS, finite_array


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def action_catalog():
    actions = [np.zeros(6)]
    labels = ['off']
    for i, jet in enumerate(JETS):
        for q in (1.43, 2.86):
            a = np.zeros(6); a[i] = q
            actions.append(a); labels.append(f'J{jet:02d}_q{q}')
    return np.array(actions), labels


class TrialData:
    def __init__(self, config):
        self.config = config
        self.model, self.payload = load_b54(config['model'])
        if sha256(config['dataset']) != self.payload['training_data']['dataset_sha256']:
            raise ValueError('只允许冻结旧模型登记的训练数据；禁止验证集/更换数据')
        rows = []
        with Path(config['dataset']).open() as f:
            for i, row in enumerate(csv.DictReader(f)):
                if row['split'] != 'training': raise ValueError('非训练数据')
                if i % self.payload['sample_stride'] == 0: rows.append(row)
        if len({(r['source_case_id'],r['segment_id']) for r in rows}) != 1:
            raise ValueError('首版只支持一个明确连续训练片段')
        self.times = finite_array([float(r['physical_time']) for r in rows])
        if not np.allclose(np.diff(self.times), self.model.dt_s, atol=1e-8, rtol=0):
            raise ValueError('时间不连续')
        self.u = finite_array([[float(r[f'actual_massflow_{j:02d}']) for j in JETS] for r in rows])
        self.y = finite_array([[float(r[f'delta_{f}']) for f in FORCES] for r in rows])
        self.absolute = finite_array([[float(r[f]) for f in FORCES] for r in rows])
        self.reference = self.absolute-self.y
        self.na, self.nb = len(self.model.A),len(self.model.B)
        self.history = max(self.na,self.nb)
        self.steps = config['episode_slots']*400
        self.train_end = config['train_end_index']
        self.dev_begin = config['development_begin_index']
        self.train_starts = list(range(self.history,self.train_end-self.steps,100))
        self.dev_starts = config['development_starts']
        if (not self.train_starts or self.dev_begin-self.train_end < 500 or not self.dev_starts
                or any(s-self.history < self.dev_begin or s+self.steps >= len(rows) for s in self.dev_starts)):
            raise ValueError('策略训练/开发时间及历史边界不合法')
        # 全部归一化只使用策略训练时段，旧ROM系数保持冻结。
        force = self.absolute[:self.train_end]
        delta = self.y[:self.train_end]; flow = self.u[:self.train_end]
        self.abs_mean,self.abs_scale=force.mean(0),force.std(0)
        self.y_mean,self.y_scale=delta.mean(0),delta.std(0)
        self.u_mean,self.u_scale=flow.mean(0),flow.std(0)
        total=force.sum(1)
        self.reward_config=dict(mean_mode='minimize_upward_mean',upward_sign=1,
            mean_reference_N=float(total.mean()),mean_scale_N=float(total.std()),rms_scale_N=float(total.std()),
            mean_weight=config['mean_weight'],rms_weight=config['rms_weight'])
        if min(self.abs_scale.min(),self.y_scale.min(),self.u_scale.min(),total.std()) <= 1e-8:
            raise ValueError('训练尺度退化')
        self.obs_mean=np.concatenate((self.abs_mean,np.tile(self.y_mean,self.na),np.tile(self.u_mean,self.nb)))
        self.obs_scale=np.concatenate((self.abs_scale,np.tile(self.y_scale,self.na),np.tile(self.u_scale,self.nb)))

    def metadata(self):
        return dict(source_model_sha256=sha256(self.config['model']),source_dataset_sha256=sha256(self.config['dataset']),
            train_indices=[0,self.train_end],development_indices=[self.dev_begin,len(self.times)],
            train_starts=self.train_starts,development_starts=self.dev_starts,history_rows=self.history,
            source_start_time_s=float(self.times[0]),rom_dt_s=self.model.dt_s,
            observation_mean=self.obs_mean.tolist(),observation_scale=self.obs_scale.tolist(),
            reward_config=self.reward_config,split_scope='policy_internal_temporal_development_only',
            caveat='同一CFD家族；冻结ROM原来用全训练Case拟合，开发段仅对策略留出，不是独立ROM或CFD泛化测试')


class PulseEpisode:
    """每个动作=100 ROM步脉冲+300步全关。仅在400步边界决策。"""
    def __init__(self, data, start):
        self.data,self.start=data,start
        self.actions,self.labels=action_catalog()
        m=data.model; dt=m.dt_s; n=data.steps
        reference=Reference(np.arange(n+1)*dt,data.reference[start:start+n+1],max_gap_s=dt+1e-10)
        c=dict(rom_dt_s=dt,control_dt_s=100*dt,horizon_s=n*dt,reward_window_s=n*dt,
            startup_discard_s=0.,mean_scale_N=1.,rms_scale_N=1.,mean_weight=0.,rms_weight=0.,
            gas_weight=0.,switch_weight=0.,L_target=0.,target_kind='software_test',
            per_jet_max=2.86+1e-8,total_max=2.86+1e-8,max_delta=2.86+1e-8,max_active=1,
            supported_combinations=[[i] for i in range(6)],min_dwell_s=100*dt,actuator_assumption='ideal_tracking')
        self.env=ROMEnvironment(m,reference,c)
        self.raw_obs,_=self.env.reset(output_history=data.y[start-data.na+1:start+1][::-1],
            input_history=data.u[start-data.nb:start][::-1])
        self.slot=0; self.previous_cost=0.;self.total_reward=0.;self.selected=[];self.prefix=None

    def observation(self):
        base=(self.raw_obs-self.data.obs_mean)/self.data.obs_scale
        if self.prefix is None: extra=[0.,0.,0.]
        else:
            c=self.data.reward_config;p=self.prefix
            extra=[(p['mean']-c['mean_reference_N'])/c['mean_scale_N'],p['rms']/c['rms_scale_N'],
                   self.slot/self.data.config['episode_slots']]
        return finite_array(np.concatenate((base,extra))).astype(np.float32)

    def step(self, action):
        if type(action) not in (int,np.int64) or not 0 <= action < len(self.actions):
            raise ValueError('离散动作编号无效')
        first=len(self.env.logs)
        for tick in range(4):
            self.raw_obs,_,done,_,_=self.env.step(self.actions[action] if tick == 0 else self.actions[0])
        self.slot+=1;self.selected.append(int(action))
        metrics=self.env.metrics();self.prefix=metrics['six_report_sum']
        cost=objective_cost(self.prefix['mean'],self.prefix['rms'],self.data.reward_config)
        recent=self.env.logs[first:]
        mass=math.fsum(sum(r['actual'])*(r['end']-r['start']) for r in recent)
        switches=sum(r['switches'] for r in recent)
        gas=self.data.config['gas_weight_per_kg']*mass
        switch=self.data.config['switch_weight_per_component']*switches
        # gamma=1时前缀势差严格望远镜相消，回报对应最终整个episode均值/RMS，不是各小窗RMS平均。
        reward=self.previous_cost-cost-gas-switch
        self.previous_cost=cost;self.total_reward+=reward
        if not np.isfinite(reward): raise ValueError('非有限奖励')
        return self.observation(),float(reward),done

    def report(self):
        m=self.env.metrics()
        return dict(start_index=self.start,start_time_s=float(self.data.times[self.start]),
            mean_N=m['six_report_sum']['mean'],rms_N=m['six_report_sum']['rms'],
            regions=m['regions'],gas_kg=m['gas_kg'],switches=m['switches'],
            return_sum=self.total_reward,actions=self.selected,complete=self.slot==self.data.config['episode_slots'])


def evaluate(data, policy):
    reports=[]
    for start in data.dev_starts:
        episode=PulseEpisode(data,start);obs=episode.observation();done=False
        while not done:
            obs,_,done=episode.step(int(policy(obs,episode.slot)))
        reports.append(episode.report())
    return dict(mean_return=float(np.mean([r['return_sum'] for r in reports])),
                mean_N=float(np.mean([r['mean_N'] for r in reports])),
                rms_N=float(np.mean([r['rms_N'] for r in reports])),
                gas_kg=float(np.mean([r['gas_kg'] for r in reports])),episodes=reports)


def make_network(input_size, output_size):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(input_size,64),torch.nn.ReLU(),
        torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,output_size))


def train_seed(data, seed, out):
    import torch
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    input_size=len(PulseEpisode(data,data.train_starts[0]).observation())
    net=make_network(input_size,13);target=make_network(input_size,13);target.load_state_dict(net.state_dict())
    optimizer=torch.optim.Adam(net.parameters(),lr=data.config['learning_rate'])
    memory=deque(maxlen=5000);updates=0;steps=0;best=-float('inf');curve=[]
    def greedy(obs,slot):
        with torch.no_grad(): return int(net(torch.from_numpy(obs)).argmax().item())
    initial=evaluate(data,greedy)
    start_wall=time.monotonic();reason='episode_budget';last_evaluation=0
    for ep in range(1,data.config['episodes_per_seed']+1):
        if time.monotonic()-start_wall>=data.config['seconds_per_seed']:
            reason='wall_budget';break
        episode=PulseEpisode(data,int(rng.choice(data.train_starts)));obs=episode.observation();done=False;losses=[]
        while not done:
            epsilon=max(.1,1.-.9*steps/600)
            action=int(rng.integers(13)) if rng.random()<epsilon else greedy(obs,episode.slot)
            nxt,reward,done=episode.step(action);memory.append((obs,action,reward,nxt,done));obs=nxt;steps+=1
            if len(memory)>=64:
                batch=[memory[i] for i in rng.choice(len(memory),32,replace=False)]
                states=torch.tensor(np.stack([b[0] for b in batch]));actions=torch.tensor([b[1] for b in batch])
                rewards=torch.tensor([b[2] for b in batch],dtype=torch.float32)
                next_states=torch.tensor(np.stack([b[3] for b in batch]));terminal=torch.tensor([b[4] for b in batch])
                with torch.no_grad():
                    chosen=net(next_states).argmax(1)
                    values=target(next_states).gather(1,chosen[:,None]).squeeze(1)
                    expected=rewards+(~terminal).float()*values  # undiscounted finite horizon gamma=1
                predicted=net(states).gather(1,actions[:,None]).squeeze(1)
                loss=torch.nn.functional.smooth_l1_loss(predicted,expected)
                if not torch.isfinite(loss): raise ValueError('DQN loss 非有限')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10.);optimizer.step()
                updates+=1;losses.append(float(loss.item()))
                if updates%100==0: target.load_state_dict(net.state_dict())
        curve.append(dict(episode=ep,decisions=steps,return_sum=episode.total_reward,
                          epsilon=epsilon,mean_loss=float(np.mean(losses)) if losses else None))
        if ep%50==0:
            score=evaluate(data,greedy);last_evaluation=ep
            if score['mean_return']>best:
                best=score['mean_return'];torch.save(net.state_dict(),out/'policy.pt');write_json(out/'selected_development.json',dict(episode=ep,**score))
            write_json(out/'training_curve.json',curve)
            print(json.dumps(dict(seed=seed,episode=ep,decisions=steps,development_return=score['mean_return'])),flush=True)
    if not curve: raise RuntimeError('预算未完成任何训练回合')
    if last_evaluation!=curve[-1]['episode']:
        score=evaluate(data,greedy)
        if score['mean_return']>best:
            torch.save(net.state_dict(),out/'policy.pt');write_json(out/'selected_development.json',dict(episode=curve[-1]['episode'],**score))
    write_json(out/'training_curve.json',curve)
    net.load_state_dict(torch.load(out/'policy.pt',map_location='cpu',weights_only=True))
    selected=evaluate(data,greedy)
    # 保存选定策略完整的开发轨迹，便于独立重算成本和约束。
    trajectories=[]
    for index in data.dev_starts:
        e=PulseEpisode(data,index);obs=e.observation();done=False
        while not done: obs,_,done=e.step(greedy(obs,e.slot))
        trajectories.append(dict(start_index=index,report=e.report(),logs=e.env.logs))
    write_json(out/'selected_rollouts.json',trajectories)
    result=dict(seed=seed,episodes=len(curve),decisions=steps,gradient_updates=updates,
        elapsed_s=time.monotonic()-start_wall,stop_reason=reason,initial_development=initial,
        selected_development=selected,network=dict(input=input_size,hidden=[64,64],output=13,
            parameters=sum(p.numel() for p in net.parameters())),checkpoint_sha256=sha256(out/'policy.pt'))
    write_json(out/'result.json',result)
    return result


def run(config,out):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data=TrialData(config);write_json(out/'data_contract.json',data.metadata())
    actions,labels=action_catalog();write_json(out/'actions.json',dict(labels=labels,flows_kg_s=actions.tolist(),
        pulse_rom_steps=100,recovery_rom_steps=300,episode_slots=config['episode_slots']))
    baselines={}
    for a,label in enumerate(labels):
        baselines[label]=evaluate(data,lambda obs,slot,a=a:a)
    write_json(out/'baselines.json',baselines)
    seeds=[]
    for seed in config['seeds']:
        dest=out/f'seed_{seed}';dest.mkdir()
        write_json(out/'state.json',dict(status='TRAINING',seed=seed,completed_seeds=[s['seed'] for s in seeds]))
        seeds.append(train_seed(data,seed,dest))
    off=baselines['off'];best_label=max(baselines,key=lambda x:baselines[x]['mean_return'])
    comparisons=[]
    for result in seeds:
        current=result['selected_development']
        comparisons.append(dict(seed=result['seed'],mean_change_vs_off_N=current['mean_N']-off['mean_N'],
            rms_change_vs_off_N=current['rms_N']-off['rms_N'],gas_kg=current['gas_kg'],
            both_improved=current['mean_N']<off['mean_N'] and current['rms_N']<off['rms_N'],
            return_gain_vs_best_baseline=current['mean_return']-baselines[best_label]['mean_return']))
    report=dict(status='COMPLETED',scope='旧ROM内同家族策略开发试训；无独立最终评分或CFD验收',
        rl_ready=False,cfd_replacement_accepted=False,validation_read=False,
        best_baseline_by_return=best_label,comparisons=comparisons,seeds=seeds)
    write_json(out/'results.json',report);write_json(out/'state.json',dict(status='COMPLETED',seeds=config['seeds']))
    return report
