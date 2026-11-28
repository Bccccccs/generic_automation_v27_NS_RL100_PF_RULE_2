# 命令参考

一般命令在仓库根目录执行；后台启动固定在 Case 目录用源码绝对路径执行（第 4 节）。统一入口 `python scripts/workflow.py <子命令> [选项]`，子命令必须写在选项前；
`python scripts/workflow.py <子命令> --help` 显示完整参数（以 `--help` 为准，本文只列常用项）。

| 子命令 | 作用 | 实现 |
|---|---|---|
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

### Task B 自动恢复

`taskB-collect --auto-recover`根据已核实的 STAR 退出码和应用日志判定是否恢复，默认未启用。`--max-retries 5 --max-total-retries 20 --max-no-progress 2 --retry-delay 600`限制重试和冷却。每次重试使用新目录，从保存索引匹配的最新断点续算。用`--after-unit`和`--previous-out`可等待现有队列故障后接管，人工停止或正常完成不触发恢复。

采数结束后，`taskB-collect` 默认并行整理和质检4个工况，可用 `--organize-workers` 调整。已完成采数的批次可用 `--organize-only` 在新目录处理已有原始数据。传入 `--previous-out` 可链接旧目录中整理及质检均通过的完整产物，其他工况在新目录输出。实时进度见 `collection_state.json`，失败工况见 `organization_failures.json`。整理会校验终段退出状态、结果快照存在及完整原始时序，不重复计算最终 `.sim` 快照哈希。科学验收单独完成。

2026-11-11 修订：自动恢复也匹配 STAR 退出32且同时有 CUDA 702 启动超时与 AmgX_default_comm 日志的故障。

2026-11-19 增加 STAR 退出1的恢复条件。除已支持的 AMGX Thrust failure，现也识别 `AmgX_default_comm` 的 `MPI_ABORT`（MPI Errorcode 1）后出现的 Java Broken pipe 或 `ClientServerObject.getProperties()` 空指针。两条日志按出现顺序匹配。故障分类使用应用日志，内核 Xid 需另行核实。

先用 `python scripts/workflow.py taskB-collect --help` 查看参数。传入已有批次目录 `--batch`、工况计划 JSON `--plan` 和新运行目录 `--out`。计划中的每个工况应有动作表及记录 STAR 参数的 `command_context.env`。默认只盘点，实际采数需显式加 `--execute`，自动恢复还需 `--auto-recover`。采数针对 Linux 双 NVIDIA GPU 队列，启动前核对 GPU 空闲及功耗上限。

STAR 默认由队列每 0.1 物理秒保存断点。查阅 `raw_star/checkpoints/checkpoint_index.csv` 核对保存时间和文件大小。实时恢复进度见 `collection_state.json`，重试次数见 `recovery_counters.json`。
