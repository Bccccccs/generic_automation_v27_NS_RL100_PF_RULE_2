# 数据集与降阶模型（B52 → B53 → B54/B55/B56 → B06）

编号对照：用户任务单里的“任务 3 数据整理筛选”= 代码 **B53**；“B4 第一版真实 ROM”= 代码 **B54**；
产物文件名沿用 `B03_` / `B04_` 前缀。所有产物在 `artifacts/`（不入库，本地保留）。

## 1. 物理背景（解读结果时需要）

- 来流 166.67 m/s（`cifu0.sim`），方向 S1 → S2 → S3，S1 在最前。
- 底部流场强非定常：无喷气时任意 0.1 s 内六区力标准差约 0.9–1.4 kN，与喷气响应（1–7 kN）同量级，
  所以**基准必须用时间对齐的无喷气参考**，常数基准或局部喷气前基准都不可用。
- 单喷口响应：0–5 ms 本区；5–20 ms 同段镜像侧；20–100 ms **上游**区段升高（S2 喷口 → S1 约 +2 kN，
  S3 喷口 → S2 约 +2.5 kN），下游略降。要提升某段升力，用它后面一段的喷口；S3 没有下游喷口，持续控制能力弱。
- 喷气算例与参考算例从同一初始条件出发，喷气后流场逐渐分岔，留下确定性 ROM 无法解释的残差底噪：
  S1 ≈ 125 N、S2 ≈ 340 N、S3 ≈ 450 N。

## 2. B52：动作表

| 配置 | 用途 |
|---|---|
| `configs/b52/training_dt1e-4.yaml` | 训练集：6 个代表喷口（J02/J03/J09/J11/J17/J19）随机单喷，1.43/2.86 kg/s，脉宽 0.1 s，恢复 0.3 s，10.1 s |
| `configs/b52/validation_dt1e-4.yaml` | 验证集：同一设计、不同随机顺序与次数 |
| `configs/b52/calibration_*.yaml` | 早期标定 |
| `configs/b52/training.yaml`、`validation.yaml` | 旧版（非 dt1e-4），不再使用 |
| `configs/actions/temp_no_jet_11s_dt1e-4.yaml` | 无喷气参考（`runs/cifu0_nojet_11s`） |

训练/验证都是 GPU 求解（海光 8 DCU），结果在 `runs/b52_v2/training`、`runs/b52_v2/validation`。

## 3. B53：训练/验证数据集

- 代码 `flow_control/b53_dataset/`，入口 `scripts/build_b53_dataset.py`，配置 `configs/b53/data_filter.yaml`。
- 每个 Case 在 `sources` 中显式登记 `case_dir` + `split`（`training`/`validation`）；按整个 Case 分组，从不按时间行随机拆分。
- `reference_case: runs/cifu0_nojet_11s`；每个样本 `delta_Fz_* = Fz(t) − Fz_ref(t)`。参考必须无喷气、同模板、
  同时间步、覆盖全部样本时刻（否则 `REFERENCE_TIME_MISMATCH`），且不能同时登记为数据。
- 启动剔除 0.5 s；每事件取前 0.1 s 基准 + 0.2 s 恢复（`recovery_search_s`）。相邻放行事件拼成连续 `segment_id`，
  被剔除事件切断片段；ROM 只在片段内构造滞后。
- 输入 Case 至少要有 `actuation_schedule.csv`、`processed/timeseries.csv`（`physical_time`、`actual_massflow_01..24`、
  `Fz_S1L..Fz_S3R`）。命令流量不能代替实际流量，缺失值不填零。
- 现状：训练 Case 24 个事件放行 23 个（首个 0.5 s 事件因基准落在剔除段被拒）；训练集为 0.5001–10.0 s 共 95000 行。

```bash
python scripts/build_b53_dataset.py --config configs/b53/data_filter.yaml --output-dir artifacts/B53_training_data
```

产出 `training_dataset.csv`、`validation_dataset.csv`、`B03_data_quality_summary.csv`、`B03_anomalous_windows.csv`、
`B03_six_jet_response_summary.csv`。

## 4. B54：ARX + 岭回归（当前主模型）

- 代码 `flow_control/rom/b54_from_b53.py`，入口 `scripts/analysis/run_b54_rom_from_b53.py`。
  旧入口 `run_b54_real_rom.py` / `b54_real_rom.py`（常数尾段基准）已被取代，保留但不要用。
- 输入 6 路实际质量流量（J02/J03/J09/J11/J17/J19），输出六区 ΔFz；stride 10 → 有效 dt 1 ms；
  输入历史 200 步（0.2 s）、输出滞后 10、α=10、不含当前步输入。超参数只在训练集内部分块交叉验证选取。
- `configs/b54/real_rom_b53.yaml` 主模型；`real_rom_b53_aux.yaml` 辅助模型（输出整车量 `Fz_Total`、`Drag_Total`、力矩等）。

```bash
python scripts/analysis/run_b54_rom_from_b53.py --config configs/b54/real_rom_b53.yaml   # --require-validation 时验证集为空返回非零
```

产出 `artifacts/B04_real_ROM_{metrics.json,model.json,result.md,*_predictions.csv,*.png}`。
结果（B52 验证，连续滚动预测 RMSE，单位 N）：S1L 130、S1R 130、S2L 367、S2R 370、S3L 494、S3R 551；
一步预测 18–31 N；主响应区、方向全部一致，延迟误差 < 1 ms。状态 `COMPLETE`，工程验收 `REVIEW_REQUIRED`（待人工评审）。
滚动误差已接近残差底噪，说明继续提升主要靠更多、更多样的数据，而不是更复杂的模型。

## 5. B55：ARX + 非线性残差网络

- 代码 `flow_control/rom/residual_rom.py`、`train_residual_rom.py`；配置 `configs/b55/residual_rom.yaml`。
- 固定 B54 的 ARX，并联一个 57 → 32（tanh）→ 6 的输入残差分支（NumPy 实现，无需 PyTorch）；最后一层零初始化，训练前严格等于 ARX。

```bash
python scripts/workflow.py train-residual-rom --config configs/b55/residual_rom.yaml --output-dir artifacts/B55_<日期>_trial01
```

结果（`artifacts/B55_residual_20261018_trial01`）：验证滚动 RMSE 与 B54 几乎相同（差 < 0.5 N），没有实质改善。

## 6. B56：概率集成网络（参照 Phys. Fluids 论文 DOI 10.1063/5.0287427）

- 代码 `flow_control/rom/probabilistic_*.py`、`train_probabilistic_rom.py`、`evaluate_probabilistic_rom.py`；
  配置 `configs/b56/probabilistic_rom.yaml`（默认 v1：5 成员 1260→300×3→12，绝对状态）和
  `configs/b56/paper_improvement_study.yaml`（预登记的 6 候选开发研究，含可选 `prediction_mode: state_increment`）。
- 需要 PyTorch：`pip install -r requirements-rom-neural.txt`（基础流程不需要）。CPU 训练建议 `OMP_NUM_THREADS=1`。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u scripts/workflow.py train-probabilistic-rom \
  --config configs/b56/probabilistic_rom.yaml --output-dir artifacts/B56_<日期>_trial01 --require-validation
python scripts/workflow.py train-probabilistic-rom --config configs/b56/paper_improvement_study.yaml \
  --output-dir artifacts/B56_paper_study_<日期> --development-study          # 只在训练集内部选候选，再全量重训一次
python scripts/workflow.py evaluate-probabilistic-rom --model-dir <模型目录> --config <配置> --output-dir <新目录>
```

结果：
- v1 默认（`artifacts/B56_real_20261018_trial01`，24 min）：训练集比 B54 好 19.5–27.1%，**验证集六区全部变差 14.3–24.6%**，
  95% 区间实际覆盖只有 52–71%（欠覆盖）→ 泛化不足。
- 论文改进研究（`artifacts/B56_paper_study_20261018_trial01`）：5 个候选 × 3 种子完成，`increment/H20/300` 内部开发分数最好（0.2922）；
  600 宽度候选跑到一半被用户暂停（SIGINT，退出 130）。**尚未生成 `selection.json`、未做最终重训和外部评估**。
  CLI 不支持在原目录续跑，继续时用新目录，并参考该目录的 `pause_status.json`、`AGENT_HANDOFF.md`。
- 结论：当前只有 1 个训练 Case（24 次单喷），覆盖不足是主要瓶颈；不要只靠扩大网络。

## 7. B06：独立预测验证

- 配置 `configs/b06_validation/`：`control_w100_q1p43`、`duration_w050/w200/w400`、`amplitude_q0p715/q2p145/q2p86`
  （六口各单喷一次，5.8 s），以及 `pilot_*` 探针（`pilot_combo_s123_q1p43_w100` 用 `balanced_singlejet_pulses` 的 `jet_groups` 做多口同时喷）。
- 已跑完并拷回的：`pilot_6region_q1p43_w200`（0.2 s 长脉冲）、`pilot_s123_2level_w100`（0.715/2.145 kg/s），
  导入在 `runs/b06_import_20261018/`，B53 数据集在 `artifacts/B53_b06_validation_20261018/`。其余 B06 配置是否已在集群运行：未确认。
- 冻结 B54 测试结果（`artifacts/B06_linear_test_20261018/README.md`）：平均滚动 RMSE 约 291 N，相对“恒预测 0”降低约 50%；
  长脉冲 6/6 主区与方向一致但峰值低估 3–23%；2.145 kg/s 插值 3/3 一致；**0.715 kg/s 低档外推 3 个事件中方向只对 1 个**。

## 8. 后续方向（B05 建议，`artifacts/B05_next_step_recommendation.md`）

在现有 6 个代表喷口上增加独立训练 Case，丰富激励（多流量档、多脉宽、多口同时喷、不同初始相位），
并留出冻结测试 Case；暂不扩展到 12/24 个喷口。所有结论目前都是“已知数据离线评估”，
`rl_ready=false`、`cfd_replacement_accepted=false`，不能报告为 CFD 已被替代。


## 9. validation.sim 的六口喷吸模型与 Task C

自 2026-11-28 起，Task C 长程反馈训练和选型使用 334 个神经网络参数的 24 路几何迁移与阻尼记忆模型 `local`。训练使用该模型的快速响应库，同一选型背景上的减振均值决定策略种子。`attention64` 待改进，当前保留其比较评分。适用于 `taskC-long-feedback`、`taskC-long-reserve`、`taskC-long-credit`、`taskC-long-uncapped` 和 `taskC-long-variable-flow` 的新试验。11 月 27 日冻结结果以各自的实验合同为准。[局部模型说明](../artifacts/taskB_spatial24_local_seed29_20261127_trial01/README.md)

24 口组合探索入口为 `taskC-combo24-gpu`。每次最多开启两口，双口各 0.715 kg/s；两次 100 ms 决策后恢复 300 ms。2026-11-27 实际完成双卡 24 进程、1,201 个单槽动作与 2,304 条短名单两槽时序的代理评估。冻结策略在 512 条新随机背景上平均降波动 394.8 N，旧六口策略在相同背景下降 455.1 N。四个已看实测全关窗口的受控预测平均增振 208.8 N。宽模型将正负流量分支分别预测后相加；最常见异号双口在其被选中的 17 条背景上，等总流量单口替代也能达到相近收益。工程标志均为 false。[训练、冻结权重与同流量删口对照](../artifacts/taskC_combo24_gpu_20261127_trial01/README.md)

使用 `taskC-deep24-feedback` 可在冻结的 24 路宽注意力模型上训练两次 100 ms 决策。该入口只对六个已标定口探索喷吸，以全关参考的训练段生成随机相位背景，并将仅看启动前历史的策略作为对照。2026-11-27，冻结策略在 512 条新随机背景上平均减振 2.72%，在同一母轨迹后段四个实测全关背景上仅一窗预测改善，按牛顿平均增加 23.7 N。该跨相位实验假设动作增量可从 0.6 s 起点迁移。真实受控效果待验。[训练合同、方法与结果](../artifacts/taskC_deep24_feedback_20261127_trial01/README.md)

2026-11-25 冻结的 Task B v3 用 82 个工况拟合、10 个历史开发工况选型，从同一 0.6000 s 快照按 0.1 ms 原生步输出六区力增量，并用同一时刻的全关参考恢复绝对力。使用 `taskB-v3-refit` 和 `taskB-v3-predict`。另有 12 个事前锁定的多口开发工况，整窗合力均值与去均值 RMS 的变化方向同时正确 12/12，关断后最后 100 ms 为 4/12。详见[模型交接](../artifacts/taskB_v3_model_20261125_trial01/AGENT_HANDOFF.md)和[前瞻评分](../artifacts/taskB_v3_multiport_validation_20261125_trial01/README.md)。22 个最终评估工况继续封存。

Task C 当前目标为降低六区合力的整窗去均值 RMS，平均力与气量单列。13 动作的 `taskC-v3-train` 中，seed43 在 64 条代理噪声上始终执行同一固定时序，平均降幅 6.707%。同一目录的穷举在确定性均值曲线上得到 7.151%，相应固定候选的粒子复评为 6.844%。扩至 283 动作的 `taskC-v3-combinations` 中，启发式束搜索候选在该轮 64 条新代理噪声上平均降低 9.835%。两轮均以同一物理快照为条件。见[13 动作结果](../artifacts/taskC_v3_rms_20261125_trial02/README.md)及[283 动作结果](../artifacts/taskC_v3_combinations_20261125_trial03/result.json)。新时序的配对 CFD 与在线反馈仍待验证，`rl_ready=false`，`cfd_replacement_accepted=false`。

## 10. Task C 在旧 B54 上的首次 RL 试训（2026-11-11）

真实旧B54已通过`taskC-replay`复现历史预测，转换最大差约2e-11 N。
用户已确认目标：降低平均向上升力，同时降低去均值升力RMS。
`taskC-train`使用`configs/taskc/b54_dqn_trial.json`启动受限CPU试训；首次运行已完成，重试必须使用新输出目录。

动作目录为全关和六代表口×两档流量（1.43/2.86kg/s），每槽0.1s单喷+0.3s全关，四槽一回合。
方向性奖励按旧+Z向上合同保留力的符号；不把0N当跟踪目标。累计前缀成本差在gamma=1下相消为整回合均值/RMS目标，另计全程气耗及切换成本。
使用冻结旧训练Case内的时段划分，仅属于策略内部开发；ROM已拟合过该Case，不作为独立泛化证据，未读取封存验证集。

Double DQN网络1269→64→64→13，共86285参数。种子17/29/43各200回合完成；均未同时改善平均升力与RMS，综合全关最好。seed43开发RMS降低约2.87%，但平均向上力增加725.49N。
完整计划、权重、成本与轨迹审计见`artifacts/taskC_rl_b54_20261111_trial02/`。此为旧代理环境内的首次训练结果，不代表新模板或真实CFD闭环有效，两个ready标志仍false。

## 11. 从六个代表口迁移到 24 路输入

最终 ROM 的输入合同为按 J01 至 J24 排列的 24 路有符号质量流量时序，输出六区有符号力曲线。建议在新模型中按喷口共享参数，由各口相对载荷区的位置、面积、方向和命令历史生成对各区的贡献。初态和公共流动状态保留在动态模型中。当前冻结 v3 继续按六口合同复放。

六个区域目前各有一个已激励位置。训练侧同段左右口的匹配单脉冲可作空间迁移基线。互换六区输出左右次序，在 16 对匹配算例、32 个双向预测上，六区等权波形 RMSE 为 184.0 N，恒零增量为 647.9 N。两个方向复用同一对数据。此检查约束同段跨侧迁移，区内其余位置尚需带模板指纹的几何数据及新口检验。下一步应按整口留出重训共享模型，再将未知口预测事前锁定，用少量新口 CFD 检查位置迁移及适用边界。[分例复算](../artifacts/taskB_spatial_transfer_20261125_trial01/mirror_cases.csv)

2026-11-25 已安排在六例配对 CFD 和两套冻结评分完成后自动接续。首版 24 输入模型按真实几何迁移喷吸因果响应，先做六折整口留出，再对一个近点、一个远点分别做正负单脉冲前瞻验证，共 4 例、16,000 步。选口规则、冻结内容、监听器和状态见[接续流程](../artifacts/taskB_spatial24_plan_20261125_trial01/README.md)。截至当日 18:38，监听已就绪，实际几何测量、拟合与新采数待前批完成。

2026-11-25 本地 CPU 已先用已知车段和左右关系完成真实六轮整口留出。排除含目标口的全部工况后，其他五口加权、对侧拟合核、对侧实测响应库及零增量在 52 个单口的整窗波形 RMSE 依次为 489.7、404.9、190.3、618.1 N（先按工况再按口等权）。响应库在同步双口整窗为 202.3 N，切换关断末 100 ms 为 424.7 N，后者高于零增量的 278.1 N。响应库一项为观察第一轮误差后追加的回顾性对照。六折均来自同一初始快照，切换仅覆盖三个代表口。已登记的近远新口试验将另行检验同区未见位置。[六折实验及分区结果](../artifacts/taskB_spatial24_topology_lopo_20261125_trial01/README.md) · [响应库独立留口结果](../artifacts/taskB_spatial24_library_lopo_20261125_trial01/README.md)

## 12. 已训练的 24 路几何条件模型

`taskB-spatial24 train` 与 `taskB-spatial24 predict` 共用工作流入口。24 列 J01～J24 是各物理开口的有符号质量流量命令，原生步长 0.1 ms，输出为 S1L、S1R、S2L、S2R、S3L、S3R 的 +Z 力时序。训练读取 82 个历史训练工况。六个代表口提供喷、吸实测脉冲响应，其他位置由实测位置、面积、法向和车体左右关系迁移。两层小网络分别学习供体权重和跨口历史修正。仅同时一吹一吸时使用单口叠加。0.6000 s 初态的模型包保存同刻全关力，可直接导出绝对力和增量。跨初态回放可选择 `--delta-only`，绝对力比较需有相应背景。[训练与回放示例](../artifacts/taskB_spatial24_net_20261126_trial01/README.md)

六折整口留出中，单口、同步、切换整窗六区波形 RMSE 分别为 240.8、222.6、277.6 N。已有镜像库对应为 190.3、202.3、266.3 N。新网络在同步末 100 ms 为 199.6 N，切换末 100 ms 为 390.1 N，后者高于零增量的 278.1 N。前批 6 个已知口 CFD 分支已完成。J02、J09 双向同步异号均未降低整窗六区合力波动，反向之一使模板的平均轴向力降低了 17.3 N。当前模板的 Drag 沿 +X，包含 24 个 J 面、24 个 JET 面及 tail。六区 Fz 沿 +Z，各积 4 个互斥 JET 面。[本次文献与实测比较](../artifacts/taskB_spatial24_study_20261126_trial01/README.md)

近点 J10 与远点 J04 的盲测已于 11 月 26 日在 CFD 前锁定所有模型曲线，四个分支分别为每口在 0.6 s 快照上的 100 ms 单吹与单吸，随后各关断 300 ms。四例已通过正式整理和事前预测评分。J10 吹和吸的整窗合力 RMS 方向均正确。J04 吹气的 CFD 为 −88.0 N，首版预测 +131.6 N。[新口盲测结果](../artifacts/taskB_spatial24_blind_review_20261127_trial01/README.md)

### 24 路流量插值与关断记忆

`taskB-spatial24 refine` 使用同车段最近供体，按左右平均与左右差分别学习几何增益，在本口缺少的幅值上借用邻口响应曲线的弯曲程度。历史动作通过实衰减和阻尼振荡模态进入跨口读出。推理使用相同的 `taskB-spatial24 predict` 入口，模型包包含 24 路输入次序、六区输出、0.6000 s 初态的全关曲线及校验指纹。[训练、复放与模型包](../artifacts/taskB_spatial24_local_seed29_20261127_trial01/README.md)

以 82 个训练工况分别做 6 折整口、9 折整对、18 折本口整档流量留出。整档单口波形的整窗 RMSE 从首版的 145.8 降至 131.2 N。已标定口的整对留出同步波形从 137.8 升至 152.1 N，首版仍有优势。整口留出的切换末 100 ms 为 312.6 N，零增量为 278.1 N。J04 吹气的 RMS 方向在本轮回顾性检验仍判反。相同 J09→J02 切换在两个初态的真实增量尾段相差 300.9 N，需要将初始流态纳入下一步验证。纯同步同时一吹一吸按两个单口响应叠加。22 个最终工况保持封存，`rl_ready=false`、`cfd_replacement_accepted=false`。[分折与独立时序核验](../artifacts/taskB_spatial24_refinement_study_20261127_trial01/README.md) · [异号新口组合的冻结预测](../artifacts/taskB_spatial24_refinement_study_20261127_trial01/pending_forecasts.csv)

`taskB-background fit` 和 `taskB-background score` 分别冻结和评估无控背景的初始化模型。它从启动前 100 ms 六区全关历史预测接下来 400 ms 的六区背景绝对力，使用 1 ms 右端点。在同一母轨迹后段五个目标块中，11～25 ms 的线性预测优于训练均值和保持末帧，完整 400 ms 的预测波形仍由训练均值的平均误差最低。0.1 ms 的受控模型继续用对应初态的同刻全关曲线。[时间留出结果及使用方法](../artifacts/taskB_background_init_20261127_trial01/README.md)

### 24 路深层残差与空间注意力

统一入口 `taskB-deep24 train` 在单口实测库和局部模型上拟合残差。支持单口整口留出和双口整对留出。每步由六个几何区域及基础力预测共同决定六区修正。两层深度的区域 MLP 和四头注意力可按相近参数量比较。`taskB-deep24 predict` 读取同格式的 24 路有符号动作表，在原生 0.1 ms 时钟输出六区增量，0.6 s 同初态也可输出绝对力。每个权重与基础模型均有文件指纹。[完整命令、适用工况及独立评分](../artifacts/taskB_deep24_20261127_trial01/README.md)

### 24 路固定极点与空间编码比较

可用统一入口 taskB-modal24 训练或预测独立固定极点模型，taskB-deep24 的 train --variants 和 predict --head 可指定固定极点残差、完整网格 RMS 及左右共享编码版本。2026-11-28 的八个新候选均已在原生时间步复放，使用范围为同模板离线筛选。J04 单吹的中段恢复和减振方向仍需配对 CFD。[模型对照、计时和复放示例](../artifacts/taskB_encoding24_20261128_trial01/README.md)

### 双口脉冲交互与方向预测

用 taskB-pair-direction 复放两口矩形脉冲相对单口叠加的神经修正。给定对应起点全关参考可计算合力波动改变量。九折组合训练只覆盖两个切换口对，50 ms 间隔双吸的方向仍待解决。历史分支可使用第二口启动以前的重构升力。[训练、两篇磁浮文献、权重和使用示例](../artifacts/taskB_pair_direction_20261128_trial01/README.md)

已标定六口的组合还可用 taskB-pair-memory 复放同口差分响应。分符号核在整对留出同步双口的六区整窗波形为 131.1 N。反对称核在 12 条切换方向均正确，在 6 条已公开反向切换中漏判一条。50 ms 双吸两核方向仍有分歧。[训练范围、逐例评分和复放](../artifacts/taskB_pair_contrast_20261128_trial01/README.md)
