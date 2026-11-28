# AGENTS.md：接手说明

> 给任何 AI agent（Claude、Codex、Cursor 等）或新同学。读完本文即可接手；细节按需查
> [`docs/COMMANDS.md`](docs/COMMANDS.md)、[`docs/GPU.md`](docs/GPU.md)、[`docs/ROM.md`](docs/ROM.md)。
> 文档与代码冲突时以代码为准，并顺手修正文档。

## 0. 项目一句话

用 STAR-CCM+ 仿真 24 个底部喷口（J01～J24）的喷气对六区升力（`Fz_S1L … Fz_S3R`）的影响，
产出训练数据并识别降阶模型。流水线：

```text
动作 YAML → actions → ccm（STAR 求解，CPU 或 GPU）→ 自动整理 → check/figures
         → B53 数据集（ΔFz = Fz − 同时刻无喷气参考）→ B54 ARX（主模型）/ B55 / B56 → B06 独立验证
```

## 1. 接手前 5 分钟

1. 读第 4 节“当前进度”和第 7 节“已知问题”；要在新机器上开跑，直接按第 5 节做。
2. 查本地状态：`git status --short`、`git log --oneline -5`、`ls runs artifacts`。
3. 有正在跑的作业时，先看对应 `<case_dir>/AGENT_HANDOFF.md`，再让用户执行 `squeue -u $USER` 或
   `python scripts/workflow.py ccm-status --out <case_dir>/raw_star` 确认，避免重复提交。
4. 跑一遍测试确认环境：`.venv/bin/python -m pytest -q`（2026-10-29：装了 torch 为 631 passed；没装 torch 为 590 passed、14 skipped）。

## 2. 工作规则

1. **用简体中文回复**（用户是新加坡人）；代码标识符和命令保持原样。git 提交说明用中文。
2. **先问再给命令。** 路径、配置、卡数等要确认，不能把 `<尖括号>` 占位符原样交给用户。能从仓库读到的自己读，
   只问需要用户决定的事（通常 3～5 个：做哪部分、用哪个 YAML、哪台机器、CPU/GPU 与卡数、agent 只给命令还是代执行）。
3. **默认不能 SSH**：海光集群和租用容器上，agent 给出可以直接复制的命令，由用户执行并贴回输出。只有用户明确允许时，
   才用 `~/.ssh/config` 里的别名（如 `Pro6000`、`A6000`）登录只读查看；写文件、启动作业前仍要确认。不要在用户命令里加阻塞的 `sleep`。
4. **分清在哪执行。** 本地：准备、dry-run、整理、B53～B56。集群登录节点：同步、建环境、生成动作表、`sbatch`。
   计算节点：真实求解、GPU 命令。不在登录节点跑真实求解。
5. **统一入口。** 用 `python scripts/workflow.py <子命令>`，不要另写启动 STAR 或生成动作表的脚本。
6. **不伪造证据。** 不手改 `gpu_execution.json`；不把资格文件里的 `unknown` 改成 `compatible`（`sim_review.items` 只能由用户本人核实）；
   不往 `REGISTERED_LOG_PATTERNS` 填猜测的日志句式；不删旧日志来复用目录；不为跑通而关闭物理模型。未确认的事写“未确认”。
7. **每次运行一个新目录**：`runs/<工况>_<日期或JobID>`；重试新建目录，并在说明里关联上一次。ROM 产物同理：`artifacts/<模块>_<日期>_trialNN`。
8. **区分“已启动”和“已完成”。** 交付 JobID、日志路径和查看状态的命令；作业还在跑就说“已启动，未完成”。
9. **模型结论要克制。** 目前全部是已知数据的离线评估，`rl_ready=false`、`cfd_replacement_accepted=false`；
   验证集只用于最终计分，不用来选模型或调参。
10. **数据与文档不入库**：`runs/`、`artifacts/`、`archive/`、`*.sim`、`*.zip`、`*.tar.gz` 都被 `.gitignore` 排除。
    文档只保留 `README.md`、本文件和 `docs/` 下三份；阶段性报告写在对应产物目录里（如 `artifacts/<...>/README.md`），
    不要在 `docs/` 新增一次性文档。过时文档移到本地 `archive/docs_<日期>/`。
11. 用户要求暂停时立即停止（训练用 SIGINT），记录停在哪里，不自动恢复。

执行前把方案整理给用户确认：

```text
部分：<例如 GPU 求解>
机器 / 仓库：<主机 + 路径>
动作配置：<YAML；模式、时长、时间步>
模板 / 区域：<.sim 路径；区域名>
资源：<CPU 进程数 或 GPU 卡数；分区；内存>
输出目录：<新目录>
未确认项：<没有就写“无”>
```

## 3. 环境事实

| 项目 | 值 |
|---|---|
| 本地仓库 | `/Users/yanbochao/Documents/研究生/项目/generic_automation_v27_NS_RL100_PF_RULE_2`，`.venv`（Python 3.14，含 torch） |
| git | 单一主分支 `main`（2026-10-29 已把 `GPU` 分支合入）；远端 `origin` |
| 海光集群仓库 | `/public/home/yanbochao/bc/generic_automation_v27_NS_RL100_PF_RULE_2`；conda 环境 `py3.10`（`module load anaconda3/2023.09`） |
| 集群 STAR | 20.02.007-R8 双精度：`/public/home/yanbochao/apprepo/starccmplus/20.02.007-glibc2.28_double/app/20.02.007-R8/STAR-CCM+20.02.007-R8/star/bin/starccm+` |
| 集群分区 | `hx1hdnormal01`；`DefMemPerCPU=3800M`；**每个作业都必须 `--gres=dcu:≥1`**；交互用 `srun -n 1 -c N` |
| GPU 工作站 | 4 × RTX PRO 6000（SSH 别名 `Pro6000`，node01，用户 ybc，STAR 2606/21.04.007，无 Slurm，资格文件 `configs/ccm_gpu/qualification.rtxpro6000.json`）；另有 NexGPU 2 × RTX PRO 5000 租用容器。差异见 `docs/GPU.md` 第 2 节 |
| 模板 | `cifu0.sim`（仓库根，不入库，sha256 `435a9155…bf04`），**区域名 `区域`**，喷口边界 J01～J24 |
| 求解时间步 | `1e-4` s |
| 无喷气参考 | `runs/cifu0_nojet_11s`（11 s，dt=1e-4，与 B52 同模板、同初始条件） |
| 代表喷口 | J02/J03/J09/J11/J17/J19（六区各一个），流向 S1 → S2 → S3 |

## 4. 当前进度

2026-11-28，使用 52 个训练单口同刻做差识别双口响应。分符号核在 18 个整对留出同步工况的六区波形 RMSE 为 131.1 N，方向 18/18。反对称核在 12 个切换方向 12/12，J02 后间隔 50 ms 转 J09 的双吸预测 +4.7 N，实测 +66.8 N。在已公开反向切换 6 例中该核漏判一条真实减振。切换仅覆盖两个训练口对，封存 22 例，新增 CFD 为零，工程标志均为 false。[模型与复放](artifacts/taskB_pair_contrast_20261128_trial01/README.md)

2026-11-28，Task B 的 Xid 8 相关自动恢复工具、STAR 断点保存及回归测试已纳入版本控制。统一入口为 `python scripts/workflow.py taskB-collect --help`。实际采数需显式启用 `--execute --auto-recover`。工具按 STAR 退出码和已核实的 CUDA 702／AMGX 应用日志识别可恢复故障。内核 Xid 8 需另外查证。

启动范例见 [taskb_auto_recover.example.sh](examples/ccm_gpu/taskb_auto_recover.example.sh)。Agent 可按当前 CFD 的模板、动作、工况计划、运行目录、功耗和重试预算修改范例或派生脚本。涉及设备数量或续算规则时，同步检查底层工具是否支持。实际启动仍须按本文件第 2 节确认工况和资源，故障匹配规则只使用已核实的日志。批次参数、日志、断点和求解数据留在运行目录。

默认冷却 600 秒，每工况最多重试 5 次，整批最多 20 次，连续 2 次断点无进展即停止重试。重试使用独立目录，优先从保存索引和文件大小相符的最新断点续算，并核对拼接后的完整时序。启用 `--after-unit` 和 `--previous-out` 可等待旧服务故障退出后接管。正常结束、人工停止和未识别的故障均不会触发接管。工具不重置 GPU。查看 `collection_state.json` 和 `recovery_counters.json` 确认恢复状态。本次入库未启动求解。

2026-11-28，双口单口叠加加深度交互修正已完成九折整对留出。切换 12 例的六区合力 RMS 改变量 MAE 从局部模型 126.5 N 降到两种子的 99.3/87.9 N。两种子均找回 2/2 真减振，仍将 J02 吸后 50 ms 间隔 J09 吸误判为减振。该对留出后剩余 22 个组合训练样本均增振。两篇 Che 等论文按原文和 DOI 核对，力的均值和波动分别解读。新增 CFD 为 0，22 个最终工况封存，工程标志为 false。[报告、模型和复放](artifacts/taskB_pair_direction_20261128_trial01/README.md)

2026-11-28，Task C 喷口与时长长训于 16:07:25（北京时间）启动，使用 11 月 27 日的冻结 334 参数局部模型。先扫描 7,200 个动作和保持时长组合，再在 chen-csu 双 RTX PRO 5000 上按三个种子训练至 2,000 次更新，依固定选型背景决定是否续至 4,000 次。原生代理复核随训练自动执行，新增 CFD 为零，两项工程标志均为 false。[试验与实时状态](artifacts/taskC_long_port_duration_20261128_trial01/README.md)

2026-11-28，已按同一套 82 个训练工况完成八个 24 路模型的六折整口、九折整对和 J04/J10 回顾比较。原编码注意力加宽到 112 后，整口留出单口波形为 243.9 N，实测镜像库为 190.3 N。J04 吹的 200～270 ms 假峰仍在，八个新候选均把实测整窗减振判断成增振。原生复放八版逐点一致，全仓 916 项通过，新增 CFD 为 0。22 例封存，两项工程标志 false。[训练报告和模型包](artifacts/taskB_encoding24_20261128_trial01/README.md)

2026-11-28，Task C 新的长程反馈训练和策略选型采用 334 个神经网络参数的 24 路几何迁移与阻尼记忆模型 `local`。宽注意力 `attention64` 待改进，当前用于比较评分。11 月 27 日已冻结的试验按各自登记的模型解释。13:51:49（北京时间）在 chen-csu 双 RTX PRO 5000 启动连续与离散流量对照，服务 `taskc-variable-flow-local-20261128-trial01.service`。两组训练及选型完成，14:04 原生复核在新目录重试通过。32 条独立合成背景上，局部模型整窗平均减振连续组 671.4 N、离散组 670.3 N、旧两槽 780.6 N。两组终评档间使用率为零，收敛未确认。新增 CFD 为零，两项工程标志均为 false。[本轮运行与状态](artifacts/taskC_long_variable_flow_local_20261128_trial01/README.md) · [模型与使用口径](docs/ROM.md#9-validationsim-的六口喷吸模型与-task-c)

2026-11-27，已在 chen-csu 两张 RTX PRO 5000、24 个并行进程上完成 Task C 全 24 口稀疏喷吸探索，新增 CFD 为 0。首轮全扫 1,201 个单槽动作，再评估 48 项短名单的全部 2,304 条两槽时序。宽注意力模型上，冻结反馈策略在 512 条新噪声平均降低六区合力去均值 RMS 394.8 N，旧六口策略同背景降低 455.1 N。四个既有实测背景上新策略仅一窗改善、按牛顿平均增加 208.8 N。42/512 条选择异号双口，0 条选择同号双口。最高频组合 J03 吹/J19 吸后 J19 吹，在其 17 条选中背景上平均减振 726.9 N，等流量单口 J19 先吸后吹为 729.1 N。全仓 886 项通过。另，J10/J04 两条异号 CFD 的正式与补充评分已于本日完成，两种方向实测整窗波动分别增加 525.3、371.3 N。22 例封存，两项工程标志 false。[Task C 训练与复核](artifacts/taskC_combo24_gpu_20261127_trial01/README.md) · [Task B 异号实测与模型评分](artifacts/taskB_deep24_20261127_trial01/pending_scores.csv)

2026-11-27，Task C 已用冻结的 24 路宽注意力网络，从均匀随机动作训练两次 100 ms 决策的反馈策略。512 条新随机相位背景上，六区合力去均值 RMS 比全关平均降低 2.72%，比仅用启动前历史多降 0.56 个百分点。移到同一母轨迹后段四个互不重叠的实测全关背景，受控预测仅 3.7 s 起点改善（J02 吸→J09 吹，降 598.8 N），其余三窗波动增加。四窗百分比平均降低 0.61%，按牛顿平均增加 23.7 N。8 个决策原生复放一致，874 项测试通过。新策略跨相位的真实受控效果待配对 CFD，22 例封存，两项工程标志 false。[报告、策略与四窗曲线](artifacts/taskC_deep24_feedback_20261127_trial01/README.md)

2026-11-27 已在本机使用 82 个训练工况完成三个 24 路深层残差网络的比较。73,108 参数的四头注意力将训练任务波形 RMSE 从 206.8 降到 181.9 N，六折整口单口从 199.3 升到 263.2 N。已标定同步双口的九折整对末 100 ms 从 222.9 降到 193.9 N，J04 单吹的 S3L/S3R 整窗升至 315.6/371.2 N。继续以 334 参数局部模型作空间推算基准。J10/J04 异号队列的两条动作已另存深层预测，原队列正式评分后由本机监听器自动补评。22 例封存，工程标志均为 false。[模型、权重与实测对照](artifacts/taskB_deep24_20261127_trial01/README.md)

2026-11-27，首版 24 路的 J10/J04 喷吸四例已在正式整理后按事前预测评分，J04 吹气真实六区合力去均值 RMS 降低 88.0 N，首版预测增加 131.6 N。本地另以 82 个训练工况完成两种种子的 24 路几何与阻尼记忆模型。18 折单口整档流量的整窗波形 RMSE 从首版 145.8 降至 131.2 N，9 折整对留出同步波形从 137.8 升至 152.1 N。整口切换末 100 ms 从 390.1 降至 312.6 N，零增量为 278.1 N。新增模型对 J04 吹的回顾性预测依然判反。两条 J10/J04 等幅异号已启动，原事前预测和运行中追加的候选预测分别冻结，完成以原正式评分和补充评分收据为准。短历史无控背景试验已另行完成。五块时间留出上，11～25 ms 六区波形误差为线性 854 N、保持末帧 1274 N，整窗 400 ms 由训练均值胜出。22 例继续封存，两项工程标志 false。全仓 864 项通过。[背景初始化试验](artifacts/taskB_background_init_20261127_trial01/README.md) · [本轮训练与分折](artifacts/taskB_spatial24_refinement_study_20261127_trial01/README.md) · [四个新口单脉冲评分](artifacts/taskB_spatial24_blind_review_20261127_trial01/README.md) · [双口队列与正式评分](runs/taskB_spatial24_pair_20261127_trial01/AGENT_HANDOFF.md)

2026-11-26，已在 chen-csu 用 82 个历史 CFD 工况训练首个实测几何 24 路输入、六区时序输出网络。六折整口留出中，单口整窗六区波形 RMSE 为 240.8 N，镜像响应库为 190.3 N，零增量为 618.1 N。切换末 100 ms 的网络误差为 390.1 N，零增量为 278.1 N。前批 6 个分支、28,000 步已全部整理并评分。0.6 s 起点 J02 吹/J09 吸及反向使整窗六区合力 RMS 分别增加 717.3 N 和 6.4 N。四脉冲序列在同一母轨迹的 0.6 s、1.2 s 起点分别降低 7.43% 和 6.69%。几何解析已支持 STAR 完整边界名称。近点 J10、远点 J04 的四个单口分支于 15:08 冻结预测，15:10 启动，首个 J10 喷气已产生真实求解步。完成情况以本批实时状态为准。22 个封存工况保留，两个工程标志均为 false。[模型及评估](artifacts/taskB_spatial24_study_20261126_trial01/README.md) · [新口作业及评分](runs/taskB_spatial24_20261126_trial01/AGENT_HANDOFF.md)

2026-11-25 20:34（北京时间），应用户要求先在本机 CPU 对真实 CFD 做完六轮整口留出。82 个历史训练工况，52 单口、18 同步双口、12 切换，112 个折与工况组合。单口整窗波形 RMSE 按留出口等权，五口加权 489.7 N、同段镜像拟合 404.9 N、追加的同段镜像响应库 190.3 N、零增量 618.1 N。响应库切换末 100 ms 为 424.7 N，零增量 278.1 N。全仓 849 项通过，1 条警告。报告见 `artifacts/taskB_spatial24_topology_lopo_20261125_trial01/`、`artifacts/taskB_spatial24_library_lopo_20261125_trial01/`。持续采数与原定几何前瞻评分按已登记流程运行，22 例封存，两项工程标志 false。

2026-11-25 18:38（北京时间），24 输入空间迁移试验已排在当前六例及全部冻结评分之后。chen-csu 用户级监听器 `taskb-spatial24-after-phase6-20261125-trial01.path` 已启用，处于等待。几何测量、六折整口留出、近远两个新口各一喷一吸共 16,000 步及事前预测评分由同名服务串行执行。计划、状态和暂停方式见 `artifacts/taskB_spatial24_plan_20261125_trial01/README.md`。新批尚未触发，两个工程标志均为 false。

2026-11-25 17:32（北京时间），ROM 审查首批 6 个 CFD 分支、28,000 步已在 chen-csu 两张 RTX PRO 5000 上启动，未完成。持久服务 `taskB-rom-phase6-20261125-trial01.service` 先跑 0.6000 s 的 seed43；状态、日志、暂停和评分完成标志见 `runs/taskB_rom_phase6_20261125_trial01/AGENT_HANDOFF.md`。两个起始快照同属一条母轨迹。0.6 s 三条新增受控时序的 v3、正负 FIR 与单口响应库预测已锁定。12 个历史开发多口工况上，整窗合力去均值 RMS 改变量 MAE 分别为 v3 122.3 N、FIR 51.3 N、单口响应库 93.7 N；FIR 在最后 100 ms 已归零。五口迟开诊断的合力波形在该尾窗均由零增量基线胜出。见 `artifacts/taskB_rom_comparison_20261125_trial01/`、`artifacts/taskB_late_onset_20261125_trial01/`、`artifacts/taskB_rom_phase6_forecasts_20261125_trial01/`。22 个封存工况继续封存，两个工程标志均 false。

2026-11-25 Task C 已按用户新目标完成仅降低六区合力去均值RMS的代理试训。冻结11/25 v3，新增统一入口 taskC-v3-train。种子17/29/43各100回合、400决策、337更新；64条独立代理噪声的RMS降幅为3.106%/4.136%/6.707%。完整28561时序以确定性均值曲线枚举，最优7.151%，固定候选独立粒子复评6.844%。seed43每次输出同一J19喷→J02喷→J11吸→J02喷序列，当前未体现噪声自适应。842项全仓、44项相关测试通过。产物 artifacts/taskC_v3_rms_20261125_trial02/，trial01预检收据失败保留。1.2s新相位的配对CFD动作已准备，实际求解待确认快照/资源/新输出，在线反馈接口未接入。rl_ready=false，cfd_replacement_accepted=false。

2026-11-25 Task B v3 多喷口前瞻验证完成。已核对 validation.sim 六区原生报告的 +Z 方向与 24 个互斥 JET 底面积分面，Jet_Reaction_Z 单独积分 J01～J24 表面压力与剪切。冻结模型在 4 个未参与训练或选型的家族、12 个开发工况上，整窗合力均值和去均值 RMS 的变化方向均为 12/12 正确，幅值 MAE 分别为 110.2、122.3 N；关断后最后 100 ms 两项同时正确仅 4/12。22 个封存工况保持关闭，两个工程标志均为 false。见 `artifacts/taskB_v3_multiport_validation_20261125_trial01/README.md`。

2026-11-25 Task B v3 代理重训完成。82 个训练工况（29 家族）按原生 0.1 ms 拟合，10 个历史开发工况选轮次。重训 v3 的六区掩码内 RMSE 为 291.52 N（旧 300.22 N），合力均值变化 MAE 为 153.92 N，去均值 RMS 变化 MAE 为 60.74 N。12 个新增开发工况预测已锁定，待科学放行后计分；22 个封存工况未打开。梯度训练用 CPU，RTX PRO 5000 已逐例复核概率评分。全仓 838 项通过。冻结权重、复放命令和适用范围见 `artifacts/taskB_v3_model_20261125_trial01/AGENT_HANDOFF.md`。两项工程标志仍为 false。

2026-11-25 13:08（北京时间），Task B 整理及标准质检已完成，135/135 工况通过。合并原始和标准时序均逐工况复核，分别合计 639700 步。16 个进程用时约 1 分 54 秒，复用 9 个已通过工况，新整理 126 个。两个全关工况均有 `Jet_Reaction_Z` 非零警告，科学验收待完成。未启动新求解或 ROM 训练。全仓 838 项测试通过，1 条既有绘图警告。产物和状态见 `runs/taskB_collect_bidirectional_20261125_trial01/`。

2026-11-25 13:00（北京时间），Task B 的135/135工况均完成求解，共639700步。最后一个 J17→J09 间隔300 ms切换喷气到1.4000 s，原始CSV为8000步，STAR退出0且终段快照存在。12:06进入自动整理，检查时已生成9份原始合并完整性报告和8份标准质检报告，8份 `run_success_flag=true`。其余工况仍在整理，科学验收待完成。双卡已释放，未新增重试。见 `runs/taskB_collect_bidirectional_20261119_trial01/`。

2026-11-25 10:35（北京时间），Task B 已完成134/135工况、631700/639700计划步。第129～134工况原始数据、STAR退出码及终段快照复核通过。最后一个工况 J17→J09 间隔300 ms切换喷气正在双卡求解，已至1.1214 s（5214/8000步），终点1.4000 s。自上次检查没有新增重试，整批剩5次。统一整理和科学验收待完成。

2026-11-24 07:57（北京时间），Task B 已完成126/135工况、581200/639700计划步。第122～126工况原始数据及终段快照复核通过。第123～125工况合计自动重试4次，均已续完。第124工况由新增的 AMGX MPI_ABORT 加 Java Broken pipe 日志规则实机接管，从0.8000 s续完。整批剩5次自动重试。第127工况 J09→J17 间隔50 ms切换喷气正在双卡求解，已至0.9113 s（3113/5500步）。整批整理和科学验收待完成。

2026-11-23 14:56（北京时间），Task B 已完成121/135工况、549700/639700计划步。第120～121工况各5500步原始数据及终段快照复核通过。第122工况 J09→J02 间隔300 ms切换吸气正在双卡求解，已至0.9069 s（3069/8000步）。上午以来未新增重试，整批剩9次。整批整理及科学验收待完成。

2026-11-23 09:13（北京时间），Task B 已完成119/135工况、538700/639700计划步。第116～119工况原始数据及终段快照复核通过。第117工况 J02→J09 间隔300 ms切换喷气遇到 CUDA 702，从0.9000 s自动续至1.4000 s，8000步拼接核验通过，内核 Xid 未确认。整批剩9次自动重试。第120工况 J09→J02 间隔50 ms切换吸气正在双卡求解，已至0.8783 s（2783/5500步）。整批整理和科学验收待完成。

2026-11-22 20:25（北京时间），Task B 已完成115/135工况、512700/639700计划步。第115工况 J02→J09 间隔50 ms切换喷气遇到 AMGX Thrust failure，从1.0000 s自动续至1.1500 s，5500步拼接核验通过。整批剩10次自动重试。第116工况 J02→J09 间隔300 ms切换吸气正在双卡求解，已至1.0126 s（4126/8000步）。整批整理和科学验收待完成。

2026-11-22 15:06（北京时间），Task B 已完成114/135工况、507200/639700计划步。第112～114工况原始数据及终段快照复核通过。第115工况 J02→J09 间隔50 ms切换喷气正在双卡求解，已至0.6126 s（126/5500步）。自上午未新增重试，整批剩11次额度。整批整理和科学验收待完成。

2026-11-22 08:43（北京时间），Task B 已完成111/135工况、491700/639700计划步。第107～111工况原始数据及终段快照复核通过。第110工况 J11/J19 吸气因 CUDA 702 超时退出，已从0.8000 s自动续完并通过拼接核验，内核 Xid 未确认，整批剩11次自动重试。第112工况 J02→J09 无间隔切换吸气正在双卡求解，已至0.9271 s（3271/5000步）。整批整理和科学验收待完成。

2026-11-21 20:52（北京时间），Task B 已完成106/135工况、471700/639700计划步。第105～106工况原始数据及终段快照复核通过。第107工况 J09/J19 同步喷气正在双卡求解，已至0.7248 s（1248/4000步）。自上次检查未新增重试，整批剩12次额度。整批整理及科学验收待完成。

2026-11-21 16:52（北京时间），Task B 已完成104/135工况、463700/639700计划步，第94～104工况原始数据及终段快照复核通过。第98工况 J03/J09 吸气出现两次 AMGX Thrust failure，分别从0.7000 s、0.8000 s自动续算，完整4000步覆盖通过。整批剩12次自动重试额度，内核 Xid 未确认。第105工况 J03/J19 同步喷气正在求解，已至0.7430 s（1430/4000步）。整批整理及科学验收待完成。

2026-11-20 17:56（北京时间），Task B 第94/135工况 J02/J11 同步吸气推进至0.8320 s（2320/4000步）。第84～93工况的完整原始数据及终段快照已核对。累计93工况、419700/639700计划步完成。本轮无新增自动重试，剩14次额度。整批整理和科学验收待完成。

2026-11-19 22:11（北京时间），Task B 正在运行第84/135工况 J02/J03 同步吸气，推进至0.9617 s（3617/4000步）。第82工况 J02/J09 同步吸气已完成，第83工况对应喷气复用历史结果，两者完整原始数据复核通过。累计83工况、379700/639700计划步完成。本轮无新增自动重试，剩14次额度。整批整理和科学验收待完成。

2026-11-19 18:35（北京时间），Task B 历史复核已完成，第81工况 J19 喷气从1.0000 s续至1.1000 s，STAR退出0，拼接后5000步原始数据复核通过。累计81/135工况、371700/639700计划步完成。第82工况 J02/J09 双口吸气正在运行，到0.6333 s（333/4000步）。本轮未新增自动重试，剩14次额度。整批整理和科学验收待完成。见 `runs/taskB_collect_bidirectional_20261119_trial01/`。

2026-11-19 16:55（北京时间），Task B 第81/135工况 J19 +1.43 kg/s、200 ms喷气于11月18日21:12退出队列。STAR 在1.0702 s（4702/5000步）后因 AMGX `MPI_ABORT` 退出1，Java 随后报告属性空指针，旧规则未自动恢复。现已适配该真实日志序列和上次同类的 Java Broken pipe 序列。两份现场日志复核通过，全仓837项测试通过，1条绘图警告。内核 Xid 未确认。累计80工况、366700/639700计划步完成。新服务 `taskB-collect-bidirectional-20261119-trial01.service`（PID 1641808）已启动，正在复核历史结果，之后从1.0000 s续算至1.1000 s。双卡各250 W，整批已用6次自动重试，剩14次。新产物见 `runs/taskB_collect_bidirectional_20261119_trial01/`。

2026-11-18 15:22（北京时间），Task B 服务仍在运行，第79/135工况 J19 +1.43 kg/s、50 ms喷气推进至0.7831 s（1831/3500步）。第76～78工况原始数据复核通过，成功终段快照存在。累计78工况、358200/639700计划步完成，自上午检查后未新增重试，剩14次自动恢复额度。统一整理和科学验收待完成。实时状态见 `runs/taskB_collect_bidirectional_20261117_trial01/`。

2026-11-18 08:35（北京时间），Task B 新队列仍在运行，第76/135工况 J17 −1.43 kg/s、200 ms吸气已到0.8000 s（2000/5000步）。75工况、344700/639700计划步完成。第73工况J11喷气出现CUDA 702、AMGX MPI_ABORT、STAR退出32，已自动从0.7000 s恢复并补齐至1.1000 s，完整5000步原始数据复核通过。本轮重试1次，跨上轮累计6次，剩14次额度。本次Xid未确认。统一整理和科学验收待完成。服务及交接见 `runs/taskB_collect_bidirectional_20261117_trial01/`。

2026-11-17 18:46（北京时间），用户授权继续 Task B 双向非周期采数。新服务 `taskB-collect-bidirectional-20261117-trial01.service`（PID 1448114）已启动，双 RTX PRO 5000 各250 W。新目录 `runs/taskB_collect_bidirectional_20261117_trial01/`，数据继续写入14T盘。服务启动后正在复核可复用的历史结果，首个待求解仍为第70/135工况 J11 吸气，预定从0.7000 s续算至0.9500 s。按原整批20次自动恢复额度扣除上轮已用5次，本轮最多再自动恢复15次。实时状态见新目录 `run_console.log` 和 `collection_state.json`。

2026-11-17 Task B 双向非周期采数在第70/135工况停止。J11 吸气 −1.43 kg/s、50 ms 在 0.7505 s 留下第1505/3500步，STAR 随后因 AMGX 通信器 rank 1 `MPI_ABORT` 退出1，队列于05:32:39（北京时间）退出。原日志缺少自动恢复所需的 `AMGX ERROR: Thrust failure`，本次未重试。最新可用于续算的索引断点为0.7000 s，大小已核对。69/135工况、320700/639700步已逐步复核原始数据完整性，包含30对喷/吸、2个全关参考、7个诊断；此前5次自动续算均已补齐。统一整理和科学验收待完成，未启动新ROM训练。双卡空闲，未重启采数。详情见 `runs/taskB_collect_bidirectional_20261112_trial01/AGENT_HANDOFF.md`。

2026-11-12 用户决定取消周期喷气控制并将吸气与非周期喷气逐一对标。新计划有63对动作（36单口、15双口、12切换）和2个全关参考，排除12个周期工况。另保留7个低流量先导为诊断。63个吸气配对全部逐行审计和dry-run通过。新采数服务 `taskB-collect-bidirectional-20261112-trial01.service`（PID928952）已启动，目录 `runs/taskB_collect_bidirectional_20261112_trial01/`。上轮交接超时后两旧服务均已退出，最后J11工况数据已通过完整性核验。新批次待实际采数和科学验收，未训练新ROM。

2026-11-12 用户要求稍等，吸气样本仍在扩充。已停止taskB-collect-suction-20261112-trial02，停在历史结果核验阶段，尚未启动吸气STAR。等待扩充计划确认。


2026-11-12 吸气队列恢复：旧吸气服务等待旧调度退出30秒超时，旧J11 2.86 kg/s实际完成，4000步、1.0s快照及通量核验通过。修正停止信号先退出Popen.wait再清理子进程，交接最长等待120秒，失败记录STOPPED。新增回归测试，相关63项通过；修复前吸气配置全仓794项通过。七份吸气输入经独立逐行核对，用户授权继续。新服务taskB-collect-suction-20261112-trial02复用72工况计划，在14T盘新目录优先跑J02 20ms，原重试规则沿用。最新状态见runs/taskB_collect_suction_20261112_trial02/AGENT_HANDOFF.md。


2026-11-12 14:59（北京时间），用户要求加入吸气并暂缓周期喷气。Task B 新队列 `taskB-collect-suction-20261112-trial01.service`（PID 919197）已启动，等待旧队列第19工况 J11 2.86 kg/s 跑完后接手。旧调度已暂停，当前 STAR 仍运行。7个负流量动作审计与 dry-run 通过，J02 20ms先导在前，随后六个代表喷口各100ms，均−0.715kg/s。12个周期工况已移出本轮，保留配置。新队列72工况含可复用数据，状态及操作见 `runs/taskB_collect_suction_20261112_trial01/AGENT_HANDOFF.md` 和 `COMMANDS.md`。本批吸气尚未实际求解与验收，尚未训练新ROM。相关测试47项通过。


2026-11-11 16:35，Task B 自动恢复已实机验证一次。第9工况 J03 0.715 kg/s 于12:30出现CUDA 702、AMGX MPI_ABORT、STAR退出32，内核Xid未核实。队列冷却600秒后从0.8s断点在retry001续算，13:44到1.0s，STAR退出0且原始数据通过队列核验。随后完成第10工况，当前第11/77工况J03 2.145 kg/s运行至约0.7544s，已有10工况/79000计划步完整原始数据，统一质检待完成。整批已自动重试1次。


2026-11-11 Task C C6 已完成。统一入口 `taskC-reachability` 在单线程 CPU 上枚举冻结旧 B54 的 32 个训练初态和 3 个重叠开发初态，每初态 28,561 条序列，计时阶段 150.57 s。双指标改善 0/999,635，当前固定域内所有非全关序列均提高有符号向上均值（至少 120.23 N），每个初态都有降低 RMS 的权衡序列。2,186 组直接回放核验通过，相关 89 passed，全仓 794 passed、1 个既有绘图 warning。产物见 `artifacts/taskC_reachability_20261111_trial01/`。C7 建议先检验脉冲时相与恢复长度，C8 暂缓。未读取封存验证数据或预测，`rl_ready=false`、`cfd_replacement_accepted=false`。

2026-11-11 Task C首轮RL已完成：用户授权使用旧B54尝试训练，目标降低平均向上升力和RMS。新增方向性奖励及`taskC-train`，CPU单线程Double DQN 1269→64→64→13（86285参数），单口1.43/2.86kg/s、0.1s喷气+0.3s恢复；种子17/29/43各200回合、800决策、737次梯度更新，服务`taskC-rl-b54-20261111-trial02`正常退出。仅旧训练Case内部策略开发，未读取验证集，未干预Task B。三个策略均未同时改善两个指标，综合全关最好；seed43 RMS约降2.87%但平均向上力增加725.49N。产物`artifacts/taskC_rl_b54_20261111_trial02/`含权重/曲线/独立轨迹审计；trial01启动未确认保留。相关85 passed、全仓790 passed+1既有warning；rl_ready=false、cfd_replacement_accepted=false。下一步优先检查当前动作域可达改善，不自动追加训练。


2026-11-11：用户截图确认09:38:09 GPU1 PCI c1:00 Xid8，STAR CUDA 702/MPI_ABORT/退出32；J02 2.86 kg/s工况停于0.839s。前7工况已有完整原始数据（含长参考4.9s），科学验收待审。原自动恢复只识别退出1/AMGX Thrust，未接管。现新增退出32、CUDA 702、AMGX communicator联合匹配，相关41项测试通过。用户授权启用修订方案，从0.8s断点在新队列重跑第8/77工况，服务taskB-collect-auto-20261111-trial01，交接见runs/taskB_collect_auto_20261111_trial01/AGENT_HANDOFF.md。两卡250W，后续自动重试限额与冷却沿用原配置。


2026-11-10 自动恢复备用（最新）：用户授权准备自动拉起、下次中断换上以支持整夜采数。已部署`taskB-collect-auto-20261110-trial01.service`，新目录`runs/taskB_collect_auto_20261110_trial01/`，等待当前trial02服务故障退出，不暂停/打断现有求解。仅有明确STAR返回1+AMGX Thrust failure才接管或重试；初次和后续均等待600秒，每工况最多5次、整批20次、连续两次无checkpoint进展停止；人工暂停、预检和未知失败不重试，不GPU reset。新尝试独立目录并保留全部日志，完整工况跳过，索引断点恢复，数据在14T盘同名目录。782 passed、1个既有warning；实机故障自动接管尚未验收。暂停整批须停止auto备用和trial02两个服务，见新目录COMMANDS.md。科学待审、无ROM训练。


2026-11-10 用户授权再次续跑（最新）：已在新目录`runs/taskB_collect_250w_periodic2s_20261110_trial02/`启动systemd unit `taskB-collect-250w-periodic2s-20261110-trial02`。复用77工况的2秒周期计划，四个完整先导已跳过，长参考使用14T盘上轮3.1s索引断点续算至4.9s；本轮不使用handoff。两卡250W，队列PID484619、ccm启动器PID484726。新产物在`/mnt/data14t/ybc/taskB_collect_250w_periodic2s_20261110_trial02/`。本轮GPU预检已PREFLIGHT_PASSED，STAR加载3.1s断点并完成分区配置；尚未核实新增求解步，实时状态见新队列及其raw_star/gpu_execution.json。9项采数测试通过，旧日志与断点保留，失败停止不自动重试。


2026-11-10 18:52（最新失败）：250W双卡/590.48.01-open/ECC下GPU0 PCI81:00再次Xid8（用户sudo journalctl确认），pid413828 star-ccm+、7秒watchdog，随后AMGX Thrust failure、rank0 MPI_ABORT、STAR返回1。本段3724步停3.1724s，保留14T盘3.1s checkpoint。新旧采数unit均failed，无求解运行；接续服务另有旧调度30秒退出超时，状态JSON可能残留等待。未自动重启；2秒周期计划保留。完整证据`artifacts/taskB_xid8_250w_20261110_trial01/AGENT_HANDOFF.md`。


2026-11-10 Task C真实旧B54接入：传输包在`/home/ybc/projects/ROM_models_20261110_181227/payload/`。新增`taskC-replay`及物理单位适配器，历史训练/验证滚动预测最大差约2e-11 N，复现原误差；产物`artifacts/taskC_b54_import_20261110_trial01/`。用户已确认降低平均向上升力、降低RMS；现奖励仍为目标跟踪，方向性目标接入待完成。未训练RL、未启动CFD，不代表validation.sim有效，两个ready标志仍false。

2026-11-10 Task C 奖励审核修正：奖励窗口校验要求启动剔除段+窗口不超过总时长（1e-12 s 容差）；均值/RMS主奖励仍待窗口就绪，耗气和喷口分量变化成本从首个控制决策累计，短尾步按实际时长计费。info及合成冒烟日志提供奖励分解和全episode成本汇总；默认metrics仍按主指标窗口统计，不能当作全episode成本。前后冒烟/独立成本审计及测试交接见`artifacts/taskC_reward_fix_20261110_trial01/`，不改历史trial01证据。仅CPU软件修正，无正式训练/CFD，`rl_ready=false`、`cfd_replacement_accepted=false`。

2026-11-10 Task C：新增六喷口均值/去均值RMS统计、因果线性ROM代理环境、动作约束、三类基线及冻结数据配对校验接口；统一入口`taskC-smoke`仅CPU合成软件冒烟。计划/结果见`artifacts/taskC_mean_rms_20261110_trial01/`。未启动正式RL或CFD、未干预Task B；新模板六区报告含义、独立家族划分和控制目标待确认，C1生产重采样/重新辨识尚待Task B完成及科学审查。`rl_ready=false`、`cfd_replacement_accepted=false`。

2026-11-10 周期缩短修订（最新）：用户选择方案一，12个周期工况激励4s→2s，保留全部频率/流量和0.3s恢复；周期数2.5/5/10Hz改为5/10/20。77工况总844000→604000步；新配置`runs/taskB_periodic_2s_20261110_trial01/`全部逐行审计、dry-run通过，全仓715 passed。新接续队列`runs/taskB_collect_250w_periodic2s_20261110_trial01/`，unit `taskB-collect-250w-periodic2s-20261110-trial01`为WAITING_CURRENT_CASE：仅旧调度PID412275处于SIGSTOP，当前长参考ccm PID412845和STAR继续运行、未中断。当前长参考完整结束后新队列安全终止旧调度、复用其结果并接管；失败则停，不重跑完整数据。两卡实际250W。新产物继续存14T盘`/mnt/data14t/ybc/taskB_collect_250w_periodic2s_20261110_trial01/`。状态见新队列collection_state.json/handoff_state.json。暂停整批须同时停止新旧两个unit，命令见新队列COMMANDS.md；不要单独SIGCONT旧调度。科学验收仍待审，未启动ROM训练。


2026-11-10：用户授权降功耗继续Task B采数、已完成不重跑、最后整理。实际PRO5000两卡最低上限250W（220W被拒绝），设置250W和终止chk占卡进程均因权限拒绝，待管理员处理。统一入口新增`taskB-collect`，新队列`runs/taskB_collect_250w_20261110_trial01/`等待两卡无计算进程且上限均250W后自动采数；复用0.6s前缀及四个完整先导，长参考从2.8s索引断点续算。旧独立续跑脚本及bak归档`archive/taskb_scripts_20261110_trial01/`。失败保留现场停止；全部采数完成后合并并标准整理/质检，科学验收仍待审，不启动ROM训练。用户随后指定14T盘：新产物放`/mnt/data14t/ybc/taskB_collect_250w_20261110_trial01/`，仓库Case目录保留链接，旧数据不迁移。最新交接见新队列`AGENT_HANDOFF.md`，状态以`collection_state.json`为准。


2026-11-08 恢复执行：用户已要求停止双卡0.5s试算并恢复Task B。旧试算主动停于8816步/0.4408s，保留0.44s快照；systemd停止超时后的KILL不能作为GPU卡死证据。驱动已切换590.48.01-open并重启，两卡ECC Enabled。新批次 `runs/taskB_training_restart_20261108_trial01/` 正在重新生成128份配置；新前缀PID75951（unit `taskB-training-prefix-20261108-trial01`）已启动且预检通过，从根模板0开始到0.6s共11000步。串行队列unit `taskB-training-sequence-20261108-trial01` 等待准备完成、前缀和先导科学验收；未启动ROM训练。最新交接为该批次 `AGENT_HANDOFF_resume.md`。

2026-11-07 Pro5000 / Task B 更新：用户指定后续运算使用仓库根目录 `validation.sim`，
从 HF `Bccccccs/gen-data` 的 `validation.zip` 重新下载并解压，SHA-256 为
`f2403b08ddf584b4049ef8837c2804645f867cc5d290547bfdd2cf16fdcb90aa`。
2026-11-07 已通过只读宏确认：区域“区域”，物理时间 0 s、未初始化，初始步长 5e-5 s，
24 个 J 喷口和六区力报告存在。用户随后明确确认新模板 GPU 兼容性，新资格文件已生成；
上一轮前缀于4923步/0.24615s退出，无快照、原因未确认。2026-11-08已按用户要求删除旧CFD输出并保留诊断日志，
在新目录使用systemd用户服务重新启动后，本轮于967步/0.04835s出现GPU0 watchdog/Xid8、AMGX Thrust failure及MPI_ABORT，已停止，底层原因仍待排查。不得沿用下表历史数据或
`cifu0.sim` 的人工兼容结论作为新模板的证据。下载与解压交接见
`artifacts/taskB_template_20261107_trial01/AGENT_HANDOFF.md`。

| 部分 | 状态 | 位置 |
|---|---|---|
| Task B GPU故障（2026-11-08） | 本轮10:27:56 GPU0内核watchdog/Xid8，随后AMGX Thrust failure、MPI_ABORT、STAR返回1；967/11000步、0.04835s，无快照。前缀与队列已停止，77支未启动；未自动重启。队列事后INT清理会干扰原故障记录，已修复，相关13项测试通过。优先排查驱动/AMGX/Blackwell双卡路径，尚不能判坏卡或过热 | 前缀 `runs/taskB_prefix_20261108_trial03/`；队列 `runs/taskB_sequence_20261108_trial02/`；本轮证据与判断 `artifacts/taskB_gpu_fault_20261108_trial01/`；上一轮原因仍未确认 |
| 无喷气参考 11 s | 完成（GPU） | `runs/cifu0_nojet_11s` |
| B52 v2 训练 10.1 s / 验证 | 完成（GPU） | `runs/b52_v2/training`、`runs/b52_v2/validation` |
| J02 直接吸气诊断 | 单工况短脉冲通过：反向 100/100、关断回零；生产负动作未接入，未并入 B53 | [GPU 手册第 9 节](docs/GPU.md#9-j02-直接吸气物理试验已通过生产负动作尚未接入)；本地 `runs/taskA_J02_direct_suction_20261104_094728_trial01/` |
| B53 数据集 | 完成，训练 24 事件放行 23 | `artifacts/B53_training_data/` |
| B54 ARX + 岭回归 | 完成，`REVIEW_REQUIRED`；验证滚动 RMSE S1≈130、S2≈370、S3≈494–551 N，已接近底噪 | `artifacts/B04_real_ROM_*` |
| B55 残差网络 | 完成一次训练，与 B54 几乎无差别 | `artifacts/B55_residual_20261018_trial01` |
| B56 概率集成 | v1 默认训练完成，验证比 B54 差 14–25%；论文改进研究 **被用户暂停**（5/6 候选完成，未选择、未最终重训） | `artifacts/B56_real_20261018_trial01`、`artifacts/B56_paper_study_20261018_trial01` |
| B06 独立验证 | 2 个探针算例已跑并用冻结 B54 测试（低档 0.715 kg/s 外推方向错误）；其余 7 个配置是否已运行未确认 | `configs/b06_validation/`、`runs/b06_import_20261018`、`artifacts/B06_linear_test_20261018` |
| cifu-j0 新模板 | 无喷气参考 0.33 Hz 大幅振荡，不可用，原因未查明 | `runs/j0ramp_nojet_11s_dt5e-4_gpu8_20261014` |
| 资格自动生成 / Pro6000 部署 | 自动生成与 4 卡参数 dry-run 通过；用户因 GPU 占用仅授权 dry-run，未启动真实求解 | `artifacts/pro6000_qualification_deploy_20261031_trial01/`；远端独立版本 `/home/ybc/ccm_deployments/qualification_20261031_8d58ff80_r2/source` |

下一步建议（等用户决定）：在 6 个代表喷口上增加独立训练 Case 并丰富激励（多流量档、多脉宽、多口同时喷），
留出冻结测试 Case；或继续 B56 论文研究（新目录，参考暂停目录的 `pause_status.json`）。详见 `docs/ROM.md`。

## 5. 从零开始：在一台新 GPU 机器上跑通第一个算例

新租一台英伟达机器、或第一次在某台机器上跑本项目时，按顺序做。每一步都给出验收方法，前一步没过不要往下走。
细节和字段表见 [`docs/GPU.md`](docs/GPU.md) 第 2、4 节；海光集群按 `docs/GPU.md` 第 3 节操作，资格文件参照该文 4.5。

### 5.1 先问用户（一次问清）

1. 哪台机器？SSH 别名或登录方式（有 `~/.ssh/config` 别名且用户允许时，agent 可以直接只读查看；否则给命令让用户执行）。
2. STAR-CCM+ 可执行文件的绝对路径，以及许可证或环境脚本（如 `. ~/.config/starccm/env.sh`）。
3. `.sim` 模板放在哪？是不是 `cifu0.sim`（sha256 `435a9155…bf04`）？
4. 用几张卡？是 root 运行的容器吗？
5. 第一个算例跑什么、跑多长？（建议先跑短的无喷气算例做冒烟测试）

仓库里**没有**、新机器必须从别处拿的东西：

| 依赖 | 从哪来 | 验收 |
|---|---|---|
| STAR-CCM+ 安装与许可证 | **由用户提供并完成**，agent 不处理许可证文件。Pro6000 的做法：`~/.config/starccm/env.sh` 设置 `STARCCM_HOME` 和 `CDLMD_LICENSE_FILE`，安装记录在 `~/apps/Siemens/STAR-CCM-安装说明.md` | 在仓库外运行 `starccm+ -version` 能输出版本号 |
| 英伟达驱动 | 机器自带即可；STAR 自带 GPU 运行库，Pro6000 上没有 `nvcc` 也能跑 | `nvidia-smi` 正常，驱动版本写进资格文件 |
| `cifu0.sim`（约 4.0 GB，sha256 `435a9155…bf04`） | Pro6000 仓库根目录、海光集群仓库根目录各有一份；用 `rsync -P` 拷贝 | `sha256sum` 对上 |
| Python ≥ 3.10 | 系统 Python、venv 或 conda 都可以（Pro6000 用 conda 环境 `ccm`，3.10；没装 torch，只有 B56 训练需要） | `pip install -r requirements.txt` 后测试全部通过 |
| 资格文件 | 每台机器用 `ccm-qualify` 生成（5.3）；新模板仍需人工核验 | 离线校验通过，运行时预检 `PREFLIGHT_PASSED` |
| 算例数据 `runs/`、ROM 产物 `artifacts/` | 不入库：完整副本在用户本地 Mac 仓库，原始求解结果在各求解机器的 `runs/` | 只有做 B53～B56 才需要；只跑求解时不需要 |

2026-10-29 已从 GitHub 全新克隆走过一遍 5.2～5.4：克隆、新建 venv、装依赖、跑测试（590 passed、14 skipped，跳过的是需要 torch 的测试）、
按当时的人工资格文件流程完成离线校验、生成动作表和 GPU dry-run；用占位的 starccm+ 做真实运行时，预检按预期拦截为 `STAR_VERSION_UNAVAILABLE`。
真实 STAR 求解这一步没在新机器上重新验证。

2026-10-31 在 Pro6000 的独立部署版本验证了 `ccm-qualify`、动作表生成和 4 卡参数 dry-run；修复了实际 MPI 的平台/编译器两层目录识别。
远端全仓在 `COLUMNS=240` 下为 635 passed、14 skipped、1 个既有 warning；未安装 torch 的相关测试跳过。
用户明确要求仅 dry-run，GPU 状态为 `UNVERIFIED`，运行时预检和真实求解均未执行；详见本地产物交接。

### 5.2 代码、Python、STAR

```bash
git clone https://github.com/Bccccccs/generic_automation_v27_NS_RL100_PF_RULE_2.git && cd generic_automation_v27_NS_RL100_PF_RULE_2
git log --oneline -3                       # 必须是 main 最新提交；若只有 "Add B02 sparse jet project scaffold"，说明远端还没更新，先找用户
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt    # 或 conda 环境
python -m pytest -q                        # 验收：全部通过
REPO=$PWD
STARCCM_BIN=<starccm+ 绝对路径>
SIM=$REPO/cifu0.sim                        # .sim 不入库，用 scp/rsync 传过来
sha256sum "$SIM"                           # 与用户给的值对上
(cd /tmp && "$STARCCM_BIN" -version)       # 验收：输出 "Simcenter STAR-CCM+ <发布号> Build <build> ..."；在 /tmp 运行是为了避开 2606 的模块遮蔽
nvidia-smi                                 # 验收：卡数、型号对，卡上没有别人的进程
```

root 运行的容器，启动 STAR 前还要设置
`export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PRTE_ALLOW_RUN_AS_ROOT=1 PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1`。

### 5.3 自动生成资格文件（每台新机器都要做）

推荐用统一入口只读探测当前节点，生成现有 `ccm_gpu_qualification_v1` 文件，不再复制底稿逐字段改机器信息。
下面沿用 5.2 已确认的 `$STARCCM_BIN`、`$SIM`、`$REPO`；只探测，不启动求解、不申请资源、不读取许可证：

```bash
python scripts/workflow.py ccm-qualify --starccm-path "$STARCCM_BIN" --sim "$SIM"
```

命令打印资格文件**绝对路径**，位于 `runs/_evidence/qualification_<时间>_<唯一后缀>/qualification.json`。
将打印的路径保存为 `$QUALIFICATION`，5.4 真实运行时传入 `--gpu-qualification "$QUALIFICATION"`。
每次生成使用新目录，目录内另有筛选后的 `evidence.json` 和 `AGENT_HANDOFF.md`，已有目录拒绝覆盖。

- 默认底稿是仓库 `examples/ccm_gpu/qualification.rtxpro6000.json`，与启动命令的当前目录无关。
  只有**完整 STAR build、发布号、精度、实际 `.sim` SHA-256** 与底稿相同，才能继承原人工核验项。
  原 `reviewer`、`reviewed_at`、`sim_review.items`、文档依据不改；新探测时间和底稿哈希写进生成证据。
- 已人工核验的其他版本/模板底稿可用 `--base` 指定；底稿必须包含 `sim_review.sim_sha256`，且不能含 `test_only`，
  不能有 `unknown` / `incompatible`。不匹配时停止，按 `docs/GPU.md` 4.4 完成人工核验，agent 不能自动判定 `compatible`。
- 自动采集 Linux、架构、发行版、NVIDIA / 海光型号、当前驱动、节点设备数、启动身份和原生/容器标记。
  驱动使用 `==当前版本`；海光仅按现有预检可比较的数字前缀约束，完整观测版本保留在证据中。
- 默认只从 `SLURM_JOB_ID` 判断调度方式；Slurm 必须在**已分配、RUNNING、单节点的计算环境**里执行。
  可显式传 `--scheduler manual` / `slurm`，但作业上下文不能强制改 manual，登录节点也不能冒充计算节点。
- bundled MPI 从 STAR 安装的 `mpi/openmpi/<版本>/` 查找，须有可执行的 `bin/mpirun`（允许平台或平台/编译器子目录；最多两层，不递归搜索）。
  PRO6000 已确认实际布局为 `5.0.9-cda-002/linux-x86_64-2.28/gnu11.2/bin/mpirun`。
  多版本时用 `--mpi-dir` 指向该安装内的实际版本目录；不会猜测或借用无关系统 MPI。
- `--output-dir` 可指定**不存在的新目录**。无设备、诊断超时、混合厂商/异构设备、MIG 未确认禁用时拒绝生成。

生成成功只表示**试跑事实配置和格式校验完成**；节点探测卡数不等于作业分配或可见卡数，实际分配、可见性、
设备占用、每卡一个 MPI rank 等仍由原运行时预检核对。Pro6000 已验证真实环境生成和 dry-run；真实求解和其他站点/Slurm 验证尚未完成。
机器字段的自动生成不是用户新增的兼容性批准，不复制原站点占用检查豁免。

### 5.4 动作表、dry-run、固定后台启动

本节使用 Bash；真实长作业统一使用 nohup，控制台固定 `run_console.log`，启动 PID 固定 `launcher.pid`。
先沿用 5.2/5.3 已确认的路径和资格文件。下面是4卡/1秒无喷气配置，实际卡数与工况由用户确认后填写：

```bash
CCM_PYTHON="$(command -v python)"
GPU_COUNT=4
CASE="$REPO/runs/gpu/nojet_$(date +%Y%m%d_%H%M%S)"
"$CCM_PYTHON" "$REPO/scripts/workflow.py" actions --config "$REPO/configs/actions/temp_no_jet_1s_dt1e-4.yaml" --output-dir "$CASE"
cd "$CASE"            # STAR 2606 避免模块遮蔽；源码、模板、配置均使用绝对路径
COMMON=(--schedule "$CASE/input/actuation_schedule.csv" --sim "$SIM" --starccm-path "$STARCCM_BIN"
        --manifest-template "$REPO/configs/week4/case_manifest_template.yaml"
        --region 区域 --time-step 1e-4 --np "$GPU_COUNT" --scheduler manual
        --compute-backend gpu --gpgpu "auto:${GPU_COUNT}:nomps" --mpi-driver openmpi
        --gpu-qualification "$QUALIFICATION")
declare -p REPO CASE CCM_PYTHON COMMON SIM STARCCM_BIN QUALIFICATION GPU_COUNT > "$CASE/command_context.env"
"$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm "${COMMON[@]}" --out "$CASE/dry_run" --execution-mode dry-run
```

任何准备步骤失败先检查输出，不继续启动。每个 Case 另写 `COMMANDS.md`，填好上下文的实际绝对路径，包含
[`docs/COMMANDS.md`](docs/COMMANDS.md) 第4节的固定后台启动、实时监控、一次快照、两类日志和PID命令。
新终端加载 `command_context.env` 后按本机方式加载 STAR 环境，再使用这些固定命令。

真实运行统一按 COMMANDS.md 的 nohup 命令：`< /dev/null > "$CASE/run_console.log" 2>&1 &`，紧接着把 `$!` 写入
`"$CASE/launcher.pid"`。后台启动请求不等于求解成功；已有PID/日志/raw_star目录不覆盖，重试必须新建Case。
`--np` 与 `auto:N:nomps` 的 N 使用同一 GPU_COUNT，且必须在资格范围内。Slurm 仍受调度分配生命周期限制。

### 5.5 验收与交接

```bash
python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print('预检:',(r.get('evidence') or [{}])[0].get('state'));print('最终:',r.get('state'),r.get('failure_code'));print(r.get('failure_detail') or '')" "$CASE/raw_star/gpu_execution.json"
python "$REPO/scripts/workflow.py" ccm-monitor --out "$CASE"
python "$REPO/scripts/workflow.py" check --case-dir "$CASE" --mode ccm
```

- `预检: PREFLIGHT_PASSED` 说明资格文件被接受了。预检是 `BLOCKED` 时，按 `failure_code` 查 `docs/GPU.md` 4.6 改资格文件，再换新目录重跑。
- 跑完后“最终”一行仍是 `FAILED GPU_EXECUTION_UNCONFIRMED`，这是已知现象（第 7 节）。真正的验收是
  `processed/timeseries.csv` 的行数等于求解步数，而且 `quality_report.json` 中 `run_success_flag=true`。
- 把机器、路径、资格文件名、实际命令、速度（s/步）写进 `$CASE/AGENT_HANDOFF.md`（模板见第 9 节）。
  新机器的速度同时补进 `docs/GPU.md` 第 8 节。

## 6. 各部分怎么运行

命令都在**仓库根目录**执行。本地用 `.venv/bin/python`；集群先执行：

```bash
module load anaconda3/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate py3.10
cd /public/home/yanbochao/bc/generic_automation_v27_NS_RL100_PF_RULE_2
```

### 6.1 首次使用（集群登录节点，只做一次）

```bash
bash scripts/setup_cluster_env.sh
```

代码用 `git pull` 同步；未入库的文件（`.sim`、资格文件、新数据）用 `scp`/`rsync` 单独传，并用 `sha256sum` 核对。
不要用带 `--delete` 的同步覆盖集群上的 `runs/`。

### 6.2 生成动作表（任意机器）

```bash
python scripts/workflow.py actions --config <动作YAML> --output-dir <case_dir>
```

检查 `<case_dir>/input/validation_report.json` 通过。常用配置：B52 训练 `configs/b52/training_dt1e-4.yaml`、
验证 `configs/b52/validation_dt1e-4.yaml`、无喷气 `configs/actions/temp_no_jet_<时长>_dt1e-4.yaml`、B06 `configs/b06_validation/*.yaml`。
不知道用哪个时，读候选 YAML 后用表格比较模式、喷口、总时长、窗口时长、时间步。

### 6.3 CPU 求解（集群）

```bash
CCM_REGION=区域 sbatch run_python.slurm                                                        # B52 训练集
CCM_REGION=区域 CCM_ACTION_CONFIG=configs/b52/validation_dt1e-4.yaml sbatch run_python.slurm  # 其他配置
```

- 输出 `runs/b52_v2/<配置名>_<JobID>/`，日志 `b52-ccm-<JobID>.out/.err`。
- 脚本 `REGION` 默认 `Region`，与 `cifu0.sim` 不符，**必须传 `CCM_REGION=区域`**。
- 已知问题：脚本的 `--ntasks-per-node=16 --mem=128G` 不满足 2026-10-14 后的 QOS（3.8 GB/核、必须申请 dcu），提交前要先改，见第 7 节。

手动启动（已有分配或工作站）：

```bash
python scripts/workflow.py ccm \
  --schedule <case_dir>/input/actuation_schedule.csv --sim <cifu0.sim 路径> \
  --out <case_dir>/raw_star --starccm-path <starccm+ 路径> \
  --region 区域 --time-step 1e-4 --np 8 \
  --scheduler slurm --slurm-job-id "$SLURM_JOB_ID" \
  --execution-mode run          # 改成 dry-run 只生成宏和计划，适合先在本地检查
```

### 6.4 GPU 求解

英伟达机器（工作站、租用容器）按**第 5 节**操作；海光集群按 [`docs/GPU.md`](docs/GPU.md) 第 3 节操作。要点：推荐先运行 5.3 的 `ccm-qualify`，
真实运行显式传入其打印的资格文件绝对路径；已有 `configs/ccm_gpu/qualification.<机器>.json` 也可继续显式使用。英伟达默认用仓库 PRO6000 底稿，
海光用 `--base` 指定集群上已人工核验且包含模板哈希的 `qualification.hygon.json`，`sim_review` 由用户本人核实；海光每个 shell 都要
`source <STAR根>/scripts/env.sh`；`--np` = 卡数、`--gpgpu auto:N:nomps`、`--mpi-driver openmpi`；
STAR 2606 机器上要 `cd` 到 Case 目录再用绝对路径运行。
**当前所有真实 GPU 运行都会判 `GPU_EXECUTION_UNCONFIRMED`**（日志句式未登记），验收看数据完整性和 `quality_report.json`。

### 6.5 查看状态

固定命令见 `docs/COMMANDS.md` 第4节，并在各 Case/COMMANDS.md 中写好。新终端先进入目标 Case，
加载 `. ./command_context.env`；实时监控使用 `COLUMNS=4096 "$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm-monitor --out "$CASE" --interval 1`。
一次只读快照加 `--once`；两类日志、PID和详细清单状态按同一文档执行。Slurm另查该作业的squeue/sacct。

### 6.6 整理、质检、作图

```bash
python scripts/workflow.py organize --input-dir <case_dir> --output-dir <case_dir>
python scripts/workflow.py check   --case-dir <case_dir> --mode ccm     # 未完成的算例加 --partial
python scripts/workflow.py figures --case-dir <case_dir> --mode ccm
```

验收：`quality_report.json` 中 `run_success_flag=true`、blocker 为 0；`JET_*`、`cmd_massflow_*`、`actual_massflow_*` 各 24 列齐全。

### 6.7 B53 → B54 → B55 / B56（本地）

```bash
# B53：先在 configs/b53/data_filter.yaml 登记 Case（case_dir + split），reference_case 必须同模板、同时间步
python scripts/build_b53_dataset.py --config configs/b53/data_filter.yaml --output-dir artifacts/B53_training_data
# B54 主模型（旧入口 run_b54_real_rom.py 不要用）
python scripts/analysis/run_b54_rom_from_b53.py --config configs/b54/real_rom_b53.yaml
# B55
python scripts/workflow.py train-residual-rom --config configs/b55/residual_rom.yaml --output-dir artifacts/B55_<日期>_trial01
# B56（需要 torch）
OMP_NUM_THREADS=1 python -u scripts/workflow.py train-probabilistic-rom --config configs/b56/probabilistic_rom.yaml \
  --output-dir artifacts/B56_<日期>_trial01 --require-validation
```

注意：B55/B56 配置引用 `artifacts/B04_real_ROM_model.json` 等本地产物；换了训练 CSV 要先重跑 B54，不能手改哈希。

### 6.8 换 `.sim` 模板

见 `docs/GPU.md` 第 5 节（`scripts/inspect_ccm_template.py` 预览后加 `--write`）。换模板后必须重新确认区域名、
资格文件 `sim_review.items`，并补跑同模板、同时间步的无喷气参考。

## 7. 已知问题与未确认项

| 问题 | 说明 |
|---|---|
| Task B 2026-11-17、18 的 AMGX 中止 | 旧队列分别在 J11 吸气和 J19 喷气遇到 AMGX 通信器 `MPI_ABORT`，随后 Java 报 Broken pipe 或属性空指针，STAR 退出1。11月19日补齐这两组日志的自动恢复匹配，内核 Xid 和底层原因未确认。J11 已续完，J19 保留1.0000 s断点，新队列已启动 |
| Task B 250W下复现Xid8 | 2026-11-10 18:52用户提供journal确认GPU0 Xid8；降功耗/驱动590/ECC未解决。该轮3.1s checkpoint保留；两个队列已失败、未自动重启；接续退出超时需另修，不能把残留等待状态当运行 |
| Task B 采数验收前提 | 用户已明确确认 `validation.sim` 的 GPU 模型兼容性并生成本批新资格；原 NOT_APPROVED 草稿仍保留。0.6 s 首喷流场稳定性、实际步长切换及四分支先导尚待验收，队列在对应科学验收关口等待；现有 B53 仍拒绝 `MULTI_JET_ACTIVE` |
| validation.sim 保存警告与网格/速度 | 只读确认 Volume Mesh 为 14,715,048 cells、入口 166.67 m/s（约600 km/h）；STAR提示文件在不可恢复错误后保存，影响未确认。上一轮实际步速约1.68s/步（早期窗口）；其退出原因没有明确日志证据，不能归因为过热或OOM |
| Task B 长作业托管与退出记录 | 使用systemd用户服务+nohup，已启用ybc Linger；不能只依赖聊天执行shell等待。unit名和实际配置见各Case/systemd_unit.txt。ExecStopPost调用`workflow.py taskB-record-exit`记录SERVICE_RESULT/EXIT_CODE/EXIT_STATUS，保留原始GPU状态；默认不自动重启，重试新建Case |
| 吸气先导待验收 | Task B explicit_timeline 已支持显式开启的负流量，吸气宏检查原边界类型。J02 20ms先导待真实带符号通量及回零检查，科学验收与训练仍待完成 |
| GPU 证据永远“未确认” | `starccm/runtime/gpu_evidence.py` 的 `REGISTERED_LOG_PATTERNS` 为空；登记需真实脱敏日志 + 测试 + 用户同意 |
| `run_python.slurm` 资源过时 | 16 任务 + 128G 违反 3.8 GB/核，且未申请 `dcu`；修改前需与用户确认新取值（未改） |
| STAR 2606 模块遮蔽 | 仓库 `starccm/` 包与 STAR 自带 `starccm` 模块同名；目前靠 `cd` 到 Case 目录规避 |
| 窄终端的进程匹配 | Pro6000 默认测试终端宽度会截断 `ps` 命令，按 Case 路径匹配的监控测试失败；`COLUMNS=240` 下通过。旧监控逻辑未改，长路径场景可使用宽终端或明确 `--pid` |
| GPU 与 CPU 结果等价性 | 未做对比，数值容差未冻结 |
| Task C C6 模型内边界 | 三个开发窗口重叠且来自旧训练 Case。固定序列可达边界使用整窗已知参考，属于模型内 oracle 上界，非因果、不可直接部署。数值核验通过，真实 CFD 效果、独立泛化和因果观测仍未确认 |
| cifu-j0 模板 | 无喷气参考振荡，原因未查明，不要在其上跑喷气算例 |
| 门户 GUI 会话 | 关闭 GUI 会话会杀掉其中的求解；该 shell 无 `$SLURM_JOB_ID` |
| 旧模块 | `generic_automation/`、`models/`、`rom_identifier.py`、`cases/`、`configs/config*.yaml`、`phase2_*.yaml` 属早期版本，主流程不用，未做清理 |

常见报错速查见 `docs/COMMANDS.md` 第 8 节、`docs/GPU.md` 第 6 节。

## 8. 代码地图

| 需要改什么 | 看哪里 |
|---|---|
| 子命令分发 | `scripts/workflow.py`（新增子命令要同步 `tests/test_ccm_gpu_integration.py` 的命令集合断言） |
| STAR 启动、宏、Slurm | `flow_control/cli/run_starccm.py` → `flow_control/adapters/starccm_runner.py`、`flow_control/slurm.py`、`starccm/control/` |
| GPU 预检 / 资格 / 证据 | `starccm/runtime/gpu_preflight.py`、`gpu_qualification.py`、`gpu_qualification_generator.py`、`gpu_evidence.py`、`gpu_config.py` |
| 动作生成 | `flow_control/generator/`、`flow_control/excitation_patterns/common.py`（`MODES`） |
| Task B 动作与新模板检查 | `workflow.py taskB-prepare` → `flow_control/cli/taskb_prepare.py`；`workflow.py taskB-inspect`（默认 dry-run，只读导出不推进求解）；`explicit_timeline` 模式支持绝对时间、逐口流量、分段步长，`ccm --use-schedule-time-steps` 会核验 STAR 实际时间与步长 |
| Task B 串行队列 | `workflow.py taskB-sequence` → `flow_control/cli/taskb_sequence.py`；当前家族串行采数、数据完整性/质量检查、前缀与先导验收关口及失败停止；`organize --manifest` 保留实际模板/表面证据 |
| 整理与质检 | `flow_control/star_ingest/`（`case_data_loader.py`、`physics_consistency_checker.py`）；映射表 `configs/mappings/` |
| 监控 | `flow_control/cli/ccm_monitor.py`、`ccm_status.py` |
| B53 | `flow_control/b53_dataset/builder.py` |
| ROM | `flow_control/rom/`：`b54_from_b53.py`、`residual_rom.py`、`probabilistic_*.py` |
| 测试 | `tests/`；夹具在 `tests/fixtures/`（含 `error_case/ccm_physics` 质检错误样例） |

## 9. 交接记录

多个 agent 或多轮会话接力时，在本次 `<case_dir>/AGENT_HANDOFF.md`（或 `artifacts/<产物目录>/AGENT_HANDOFF.md`）中记录；
项目级进度变化时更新本文第 4、7 节。每次准备算例同时保存 `command_context.env` 和 `COMMANDS.md`，把后台启动和监控命令固定下来。

```markdown
# 交接记录
- 更新时间 / 负责 agent：
- 用户授权范围：仅给命令 / 代执行；准备 / dry-run / 真实运行
- 当前阶段：准备中 / 运行中 / 已完成 / 失败 / 阻塞 / 用户暂停
- 机器 / 仓库路径 / git commit：
- 动作配置 / 模板 / 区域 / 时间步：
- Slurm JobID / 节点 / 资源（CPU 进程数或 GPU 卡数）：
- 实际启动命令：
- 输出目录 / 日志 / gpu_execution.json 状态：
- 已确认的事实：
- 未确认项 / 失败码及日志位置：
- 下一步：
```
