# 命令参考

一般命令在仓库根目录执行；后台启动固定在 Case 目录用源码绝对路径执行（第 4 节）。统一入口 `python scripts/workflow.py <子命令> [选项]`，子命令必须写在选项前；
`python scripts/workflow.py <子命令> --help` 显示完整参数（以 `--help` 为准，本文只列常用项）。

| 子命令 | 作用 | 实现 |
|---|---|---|
| `taskC-long-port-duration` | 冻结 334 参数局部模型，扫描 7,200 项喷口和时长组合，训练长程反馈并作原生复核。用 `--out` 指定新目录 | `flow_control/cli/taskc_long_port_duration.py` |
| `taskC-long-variable-flow` | 共用长保持响应库，训练 24 口单口连续流量与离散档位对照。可用 `--stage bank` 和 `--stage train` 分阶段执行，`--out` 指定本次产物目录 | `flow_control/cli/taskc_long_variable_flow.py` |
| `taskC-long-uncapped` | 配对复用上一轮训练和选型背景，训练无累计气量限制的 λ=1.00 长回合反馈策略，分别记录喷气和吸气量。通过 `--out` 指定新目录 | `flow_control/cli/taskc_long_uncapped.py` |
| `taskC-long-credit` | 在同一冻结响应核和背景上配对训练自由用气的 100 槽反馈策略，比较 GAE λ=0.90 与 1.00，冻结权重供原生复核。通过 `--out` 指定新目录 | `flow_control/cli/taskc_long_credit.py` |
| `taskC-long-reserve` | 同背景配对训练自由用气和前 50 槽限额 2.86 kg 的 100 槽反馈策略，复用 `--previous` 试验的冻结响应核。通过 `--out` 指定新目录 | `flow_control/cli/taskc_long_reserve.py` |
| `taskC-long-feedback` | 用连续背景和跨槽响应训练 10 秒、100 次决策的喷吸策略。双卡训练后冻结权重，原生模型逐步闭环复核 | `flow_control/cli/taskc_long_feedback.py` |
| `taskC-combo24-gpu` | 两张 CUDA 卡并行覆盖 24 口的 1,201 个喷吸动作，在覆盖全部口位的 48 项短名单上训练两槽反馈策略及同预算对照。chen-csu 使用 ccm 环境与 CuPy 14.2.0。[运行参数、结果与复现命令](../artifacts/taskC_combo24_gpu_20261127_trial01/README.md) | `flow_control/cli/taskc_combo24.py` |
| `taskC-deep24-feedback` | 用冻结的 24 路升力代理训练两次 100 ms 的随机起步反馈策略，输出冻结权重、全量固定动作对照和逐窗评分 | `flow_control/cli/taskc_deep24.py` |
| `taskB-rom-compare` | 在原生时间网格上拟合正负脉冲响应和 ARX，按工况和恢复窗口与冻结 v3 比较 | `flow_control/cli/taskb_rom_compare.py` |
| `taskB-rom-forecast` | 对 0.6000 s 共同初态的新动作表锁定候选模型预测，供配对 CFD 完成后评分 | `flow_control/cli/taskb_rom_forecast.py` |
| `taskB-prepare` | 在新 taskB 目录生成动作、配对清单、预算、逐行审计及 dry-run，不启动 STAR | `flow_control/cli/taskb_prepare.py` |
| `taskB-inspect` | 生成新模板只读宏；显式 `--execution-mode run` 时仅加载导出模型、区域、初场和报告，不推进求解、不保存模板 | `flow_control/cli/taskb_inspect.py` |
| `taskB-sequence` | 当前初始轨迹家族串行采数；接管已启动前缀，前缀/先导科学验收后继续，失败停止；不创建伪独立重复 | `flow_control/cli/taskb_sequence.py` |
| `taskB-record-exit` | systemd退出钩子，记录进程退出码/信号、STAR/GPU原始状态及最近进度，不改GPU证据 | `flow_control/cli/taskb_record_exit.py` |
| `actions` | 动作 YAML → `input/actuation_schedule.csv` | `flow_control/generator/`、`excitation_patterns/` |
| `ccm` | 生成宏、启动 STAR（CPU/GPU）、自动整理 | `flow_control/cli/run_starccm.py` → `adapters/starccm_runner.py` |
| `ccm-status` | Slurm、MPI、步数和错误状态（会回写清单） | `flow_control/cli/ccm_status.py` |
| `ccm-monitor` | 每秒只读刷新步速、进度、ETA、本机进程 | `flow_control/cli/ccm_monitor.py` |
| `ccm-qualify` | 自动探测机器并继承已核验模板，生成资格文件 | `flow_control/cli/ccm_qualify.py` |
| `organize` | STAR 输出 → 标准 Case | `flow_control/cli/organize_outputs.py` |
| `check` | 质量检查 + 诊断 PNG → `quality_report.json` | `flow_control/cli/check_case.py` |
| `figures` | 5 张 SVG 汇总图（默认从 manifest 的 0.5 s 剔除点开始） | `flow_control/cli/generate_figures.py` |
| `mock` | 不启动 STAR，用 MockDynamic24x6 跑通流程 | `flow_control/cli/run_mock_dynamic24x6.py` |
| `train-residual-rom` | B55 训练 | `flow_control/rom/train_residual_rom.py` |
| `train-probabilistic-rom` / `evaluate-probabilistic-rom` | B56 训练 / 评估 | `flow_control/rom/` |

独立脚本：`scripts/build_b53_dataset.py`（B53）、`scripts/analysis/run_b54_rom_from_b53.py`（B54）、
`scripts/inspect_ccm_template.py` / `inspect_ccm_geometry.py`（`.sim` 检查）、`scripts/setup_cluster_env.sh`（集群环境）、
`scripts/analysis/plot_raw_vs_delta.py`、`plot_report_figures.py`（汇报图）。数据集和 ROM 见 [`ROM.md`](ROM.md)。

## 1. 时间、窗口与动作表

长作业可用 `ccm --checkpoint-interval 0.1` 每0.1物理秒保存重启快照，要求与各求解步长整除；默认0关闭。
保存到 `raw_star/checkpoints/`，仅保留最近两份完成快照，索引 `checkpoint_index.csv` 保留实际时间、文件名和大小。
续算须使用存在且完成的快照、新Case目录及绝对时间动作；不能从CSV恢复CFD流场。

Task B 使用 `explicit_timeline`：每个 interval 显式给出绝对结束时间 `end`、`time_step` 和按 J01..J24 命名的逐口 `massflows`，
未列出的口关闭。`start_time` 是加载模板/快照的绝对时间；相同 `window_id` 内步长必须一致，切换步长须拆窗口。
该模式生成的元数据会自动启用 `ccm --use-schedule-time-steps`，禁止再用 `--time-step` 覆盖；宏会回读 STAR 物理时间与步长，失配即停止。
本批约定 0→0.5 s 用 5e-5 s（10,000 步），下一步到 0.5001 s，之后用 1e-4 s；续算不重置物理时间。
0.6 s 仅为待流场核验的首喷候选；dry-run 和监控摘要不构成真实步长实施证据。
以下固定步长公式适用于既有模式，不用于 Task B 分段时间表。

- `time_step`：求解器物理时间步（当前 1e-4 s）；`window_duration`：一个动作窗口的长度；`total_windows`：窗口数。
- 总物理时间 = `total_windows × window_duration`；窗口长度必须是时间步的整数倍。
- 动作 YAML 的 `time_step`、`ccm --time-step` 与 STAR 实际时间步必须一致。
- 宏在**每个求解时间步**结束后采样一行；只有每窗口一行说明代码过旧。

动作模式（`actuation.mode`）：`no_jet_reference`、`pulse_singlejet`、`step_singlejet`、`chirp_keyjets`、`prbs_demo`、
`sparse_random_groups`、`balanced_singlejet_pulses`（B52/B06 使用；可选 `jet_groups` 让指定组合同时开启）。
`pulse_singlejet`/`step_singlejet` 只读 `jet_ids[0]`。随机种子默认取 `configs/system.yaml` 的 `system.random_seed`，
可用 `actuation.random_seed` 覆盖，或用环境变量 `FLOW_CONTROL_SYSTEM_CONFIG` 指向其他 system.yaml。

## 2. `actions`

```bash
python scripts/workflow.py actions --config <动作YAML> --output-dir <case_dir>
```

产出 `<case_dir>/input/{actuation_schedule.csv, config_summary.yaml, validation_report.json}`。检查
`validation_report.json` 的 `passed=true` 且无 `errors`；无喷气工况质量流量应全零。

## 3. `ccm`

```bash
python scripts/workflow.py ccm \
  --schedule <case_dir>/input/actuation_schedule.csv --sim <模板.sim> --out <case_dir>/raw_star \
  --starccm-path <starccm+> --region 区域 --time-step 1e-4 --np 8 \
  [--scheduler slurm --slurm-job-id "$SLURM_JOB_ID" | --machinefile <hosts>] \
  [--compute-backend gpu --gpgpu auto:N:nomps --mpi-driver openmpi --gpu-qualification <资格文件>] \
  --execution-mode run
```

| 模式 | 行为 |
|---|---|
| `run` | 生成宏、启动 STAR、收集输出、自动整理到 `<case_dir>` |
| `dry-run` | 只生成宏和运行计划，不启动 STAR（本地可跑，用于检查参数） |
| `package-only` | 打包并校验已有的 `<out>/timeseries.csv` |
| `validate-only` | 只校验已打包的 Case（兼容旧流程） |

其他常用参数：`--actuation-config <YAML>`（代替 `--schedule`，现场生成动作表）、`--manifest-template`
（默认 `configs/week4/case_manifest_template.yaml`）、`--report <名称>`（额外采样的 report）、`--podkey`、
`--mpi-env NAME=VALUE`、`--no-save-result-sim`、`--non-strict-boundaries`（缺喷口边界时跳过，正式算例不要用）。
`--scheduler slurm` 只读取已有分配并生成 hostfile，不会替你申请资源。GPU 细节见 [`GPU.md`](GPU.md)。

## 4. 固定后台启动与监控

工作站和租用容器的真实长作业统一使用 **nohup + Python -u**。所有 STAR 启动仍走 `workflow.py ccm`。
`ccm-monitor` 固定显式传 `--out`，不自动选择最新目录；监控 Ctrl+C 只退出监控。

### 4.1 每个 Case 固定保存的文件

| 文件 | 作用 |
|---|---|
| `command_context.env` | Bash 路径与 COMMON 参数；只存本算例所需配置，不导出完整环境或许可证内容 |
| `COMMANDS.md` | 本算例可直接复制的准备、后台启动、监控、状态和日志命令 |
| `launcher.pid` | 后台 Python workflow 启动器 PID，启动后写入 |
| `run_console.log` | 后台 Python/预检/异常控制台 |
| `raw_star/starccm_flow_control.log` | STAR 真正启动后才可能产生的求解日志 |

准备 Case 时按照 `AGENTS.md` 5.4 写上下文，并把下面固定命令及上下文的实际绝对路径写入 Case 的 `COMMANDS.md`。
新终端进入该 Case 后执行 `. ./command_context.env`，再按本机原有方式加载 STAR 环境（Pro6000 为 `. ~/.config/starccm/env.sh`）。
`REPO`、`CASE`、`CCM_PYTHON` 和 Bash 数组 `COMMON` 均来自该上下文，不依赖当前终端是否激活了相同 Python。

### 4.2 后台启动（真实求解）

本段会启动真实求解，执行前确认所需卡空闲并已完成资格、动作表和 dry-run。使用 Bash：

```bash
cd "$CASE"
if [ ! -f "$CASE/input/actuation_schedule.csv" ] || [ ! -f "$CASE/dry_run/starccm_runtime_plan.json" ]; then
  printf '请先完成动作表与 dry-run，当前未启动。\n'
elif [ -e "$CASE/launcher.pid" ] || [ -e "$CASE/run_console.log" ] || [ -e "$CASE/raw_star" ]; then
  printf '此算例已有启动记录或求解目录；请新建算例，当前未启动。\n'
else
  nohup "$CCM_PYTHON" -u "$REPO/scripts/workflow.py" ccm "${COMMON[@]}" \
    --out "$CASE/raw_star" --execution-mode run \
    < /dev/null > "$CASE/run_console.log" 2>&1 &
  printf '%s\n' "$!" > "$CASE/launcher.pid"
  printf '后台启动请求已发出，PID=%s；请检查日志确认预检和求解状态。\n' "$(cat "$CASE/launcher.pid")"
fi
```

后台启动请求/PID 不代表预检通过、GPU执行确认或求解完成。旧 PID、日志或 raw_star 目录存在时改用新 Case；不删旧证据重试。
SSH 断开后 nohup 进程通常继续运行；服务器停止、调度分配结束或门户作业关闭仍会终止作业。

### 4.3 实时监控与状态快照（只读）

```bash
COLUMNS=4096 "$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm-monitor --out "$CASE" --interval 1
COLUMNS=4096 "$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm-monitor --out "$CASE" --once
```

`COLUMNS=4096` 减少 Linux ps 长命令截断造成的路径匹配失败。只看本机进程，CPU% 为 ps 生存期平均；
速度和 ETA 需要新增 CSV 采样。若需明确某个仍存活的启动 PID，可核对 launcher.pid 后使用 `--pid`；PID 会复用，旧 PID 不能作为独立身份依据。

### 4.4 固定日志与进程命令

```bash
tail -n 40 -f "$CASE/run_console.log"
tail -n 40 -f "$CASE/raw_star/starccm_flow_control.log"
ps -p "$(cat "$CASE/launcher.pid")" -o pid=,ppid=,etime=,stat=,comm=
"$CCM_PYTHON" "$REPO/scripts/workflow.py" ccm-status --out "$CASE/raw_star" --tail 20
```

两条 tail 各在一个终端执行，Ctrl+C 仅退出查看。STAR 日志或运行清单尚未生成时，先看 run_console.log 或只读 monitor 快照。
`ccm-status` 会更新 manifest 的检查字段，不是只读命令；返回非零或 GPU 未确认时要读具体失败码。

Slurm 的 `sbatch` 本身是后台提交。已有计算节点分配内使用 nohup 仍受该分配生命周期约束，不会额外申请或延长资源。
调度状态用 `squeue` / `sacct` 查询，资源值按站点确认，不能把登录节点的 nohup 当作计算作业。

## 5. 整理、质检、作图

```bash
python scripts/workflow.py organize --input-dir <case_dir> --output-dir <case_dir> [--star-output-dir <dir>] [--force]
python scripts/workflow.py check   --case-dir <case_dir> --mode ccm [--partial]
python scripts/workflow.py figures --case-dir <case_dir> --mode ccm [--start-time 0]
```

- `organize` 的 `--sample-ownership`：`auto` 只在 runtime CSV 自带 `window_id` 时推断为 `embedded`；只有监视器导出的旧数据必须显式指定。
- `organize --manifest` 可传入含实际模板/表面信息的 YAML 清单，避免整理时丢失来源证据；不会改变原始 GPU 执行结论。
- `check` 中的物理一致性检查默认读取 `configs/mappings/B02_boundary_mapping.csv`、`B02_report_mapping.csv`；
  manifest 顶层或 `star:` 段的 `boundary_mapping_file` / `report_mapping_file` 可覆盖。
- 验收：`quality_report.json` 的 `run_success_flag=true`、blocker 为 0；`JET_*`、`cmd_massflow_*`、`actual_massflow_*` 各 24 列齐全。

## 6. 标准 Case 目录

```text
<case_dir>/
  input/                  actuation_schedule.csv、config_summary.yaml、validation_report.json
  raw_star/               FlowControlRunMacro.java、starccm_runtime_plan.json、starccm_flow_control.log、
                          sim_template_snapshot.yaml、timeseries.csv、flow_control_result.sim、
                          case_manifest.yaml、gpu_execution.json（GPU）、
                          output/（自动收集的轻量 CSV）、out_put/（整理时归档的原始证据）
  processed/timeseries.csv
  figures/
  actuation_schedule.csv、case_manifest.yaml、quality_report.json、notes.md
```

`processed/timeseries.csv` 主要字段：`physical_time`、`window_id`、`JET_01..24`、`cmd_massflow_01..24`、
`actual_massflow_01..24`（喷入计算域为正）、`Fz_S1L/S1R/S2L/S2R/S3L/S3R`、`Fz_Total`、`Drag_Total`、
`Pitch_Moment`、`Roll_Moment`、`Jet_Reaction_Z`、`solver_status`、`case_stage`。
字段语义与 STAR report 对应关系见 `configs/week4/case_manifest_template.yaml` 和 `configs/mappings/`。

从集群拷回本地时至少拷 `input/`、`raw_star/` 中的 CSV/YAML/日志、`processed/`、`case_manifest.yaml`；`.sim` 按需。

## 7. 测试

```bash
python -m pytest -q                                                      # 全量（无 torch 时依赖 torch 的 B56 测试自动跳过）
python -m pytest -q tests/test_b53_dataset.py tests/test_b54_from_b53.py # 部分模块
```

## 8. 常见问题

| 现象 | 处理 |
|---|---|
| 结果只有每窗口一行 | 代码过旧，同步最新代码 |
| 找不到 J01 等喷口边界 | `--region` 写错；`cifu0.sim` 用 `区域` |
| `actual_massflow_*` 缺失 | 查 `raw_star/starccm_flow_control.log` 与 `raw_star/output/` |
| `organize` 找不到 CSV | 用 `--star-output-dir` 显式指定 |
| `OUTPUT_REUSE_FORBIDDEN` / 重跑混入旧结果 | 换新目录；确需覆盖整理结果才用 `organize --force`，不要删旧证据 |
| STAR 启动失败 | 依次查可执行路径（含空格要加引号）、`.sim`、`--region`、许可证/`--podkey`、残留 STAR 进程、日志第一处错误 |
| Slurm `OUT_OF_MEMORY` | 看 `sacct` 的 MaxRSS；海光集群按 CPU 数（3.8 GB/核）申请内存 |
| B53 `REFERENCE_TIME_MISMATCH` | 参考算例时间步或时长与数据 Case 不一致 |
| STAR 2606 报 `No module named starccm.__main__` | 仓库 `starccm/` 包遮蔽；`cd` 到 Case 目录再用绝对路径运行，见 [`GPU.md`](GPU.md) 2.2 |


### Task B 降功耗续采（2026-11-10）

统一入口 `workflow.py taskB-collect --batch ... --plan ... --out ... --power-limit 250 --execute`，具体绝对路径命令见 `runs/taskB_collect_250w_20261110_trial01/COMMANDS.md`。不带 `--execute` 仅核查库存。此队列按用户授权先采数后整理，不写入科学批准；复用严格核验的完整结果及保存索引匹配的最新断点，失败停止，不自动重置GPU或重试。新求解写新目录，历史数据保留；全部采数完成后合并时间序列并执行标准整理与质检。当前硬件最低250W，管理员设置功耗并释放两卡前只等待、不求解。


周期缩短修订（2026-11-10）：`workflow.py taskB-shorten-periodic`在新目录生成12个2秒周期动作、独立审计与dry-run，同时保留其他65个工况路径。正在运行的队列使用`taskB-collect --handoff`安全交接：只暂停旧调度，当前求解继续，完整成功后才启动修订队列。新旧unit及暂停整批命令见`runs/taskB_collect_250w_periodic2s_20261110_trial01/COMMANDS.md`；旧调度的T状态是有意暂停分发，不能据此判定STAR挂死，也不要单独恢复旧调度。


### Task B 自动恢复

可从 [启动范例](../examples/ccm_gpu/taskb_auto_recover.example.sh) 派生当前 CFD 批次的启动脚本。运行 `bash examples/ccm_gpu/taskb_auto_recover.example.sh --help` 查看参数，用 `TASKB_PYTHON` 指定解释器。范例默认只盘点，显式传入 `--execute` 才启动求解。按当前批次调整功耗和重试参数，运行数据放在新目录。

`taskB-collect --auto-recover`根据已核实的 STAR 退出码和应用日志判定是否恢复，默认未启用。`--max-retries 5 --max-total-retries 20 --max-no-progress 2 --retry-delay 600`限制重试和冷却。每次重试使用新目录，从保存索引匹配的最新断点续算。用`--after-unit`和`--previous-out`可等待现有队列故障后接管，人工停止或正常完成不触发恢复。

采数结束后，`taskB-collect` 默认并行整理和质检4个工况，可用 `--organize-workers` 调整。已完成采数的批次可用 `--organize-only` 在新目录处理已有原始数据。传入 `--previous-out` 可链接旧目录中整理及质检均通过的完整产物，其他工况在新目录输出。实时进度见 `collection_state.json`，失败工况见 `organization_failures.json`。整理会校验终段退出状态、结果快照存在及完整原始时序，不重复计算最终 `.sim` 快照哈希。科学验收单独完成。

本次完整绝对路径、运行状态、暂停两个服务的命令见`runs/taskB_collect_auto_20261110_trial01/COMMANDS.md`。暂停后不自动恢复，重启必须新目录。真实故障自动接管尚待观察，不据测试通过认定GPU稳定性问题已解决。

2026-11-11 修订：自动恢复也匹配 STAR 退出32且同时有 CUDA 702 启动超时与 AmgX_default_comm 日志的故障。本轮服务与状态命令见 `runs/taskB_collect_auto_20261111_trial01/COMMANDS.md`。

2026-11-19 增加 STAR 退出1的恢复条件。除已支持的 AMGX Thrust failure，现也识别 `AmgX_default_comm` 的 `MPI_ABORT`（MPI Errorcode 1）后出现的 Java Broken pipe 或 `ClientServerObject.getProperties()` 空指针。两条日志按出现顺序匹配。故障分类使用应用日志，内核 Xid 需另行核实。

先用 `python scripts/workflow.py taskB-collect --help` 查看参数。传入已有批次目录 `--batch`、工况计划 JSON `--plan` 和新运行目录 `--out`。计划中的每个工况应有动作表及记录 STAR 参数的 `command_context.env`。默认只盘点，实际采数需显式加 `--execute`，自动恢复还需 `--auto-recover`。采数针对 Linux 双 NVIDIA GPU 队列，启动前核对 GPU 空闲及功耗上限。

STAR 默认由队列每 0.1 物理秒保存断点。查阅 `raw_star/checkpoints/checkpoint_index.csv` 核对保存时间和文件大小。实时恢复进度见 `collection_state.json`，重试次数见 `recovery_counters.json`。
