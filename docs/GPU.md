# GPU 求解手册

STAR-CCM+ GPU 求解的操作步骤、资格文件、失败码、各机器差异和速度数据。
CPU 求解不需要本文，见 [`AGENTS.md`](../AGENTS.md) 第 6.3 节；英伟达新机器从零开跑见 AGENTS.md 第 5 节。代码位置：
`starccm/runtime/gpu_preflight.py`（预检）、`gpu_qualification.py`（资格文件）、
`gpu_evidence.py`（日志证据）、`flow_control/adapters/starccm_runner.py`（启动）。

## 1. 先读：GPU 结论目前怎么判

- 默认后端是 CPU。只有传 `--compute-backend gpu` 才会走 GPU 预检和 `-gpgpu` 启动。
- `--execution-mode run` 的 GPU 运行必须带 `--gpu-qualification <文件>`，否则直接拒绝。
- **`starccm/runtime/gpu_evidence.py` 的 `REGISTERED_LOG_PATTERNS` 目前为空**：还没有任何
  STAR build 的真实 GPU 日志句式登记过。所以即使求解完整跑完，`raw_star/gpu_execution.json`
  也会是 `state=FAILED`、`failure_code=GPU_EXECUTION_UNCONFIRMED`、`actual_backend=unknown`。
  本地所有真实 GPU 算例（`runs/cifu0_nojet_11s`、`runs/b52_v2/training` 等）都是这个状态。
- 因此当前的验收口径是：预检通过（证据里出现过 `PREFLIGHT_PASSED`）+ `processed/timeseries.csv`
  行数等于求解步数 + `quality_report.json` 中 `run_success_flag=true`、blocker 为 0。
  `GPU_CONFIRMED` 只有在登记真实日志句式后才可能出现。
- 不允许凭猜测往 `REGISTERED_LOG_PATTERNS` 里填句式。要登记，必须先把某个 build 的真实脱敏日志
  放进 `tests/fixtures/starccm_gpu/real/` 并写测试，再经用户同意。

## 2. 机器一览

| 机器 | 硬件 / STAR | 调度 | 关键差异 |
|---|---|---|---|
| 海光集群（`hx1hdnormal01`） | 8 × 海光 DCU BW（gfx936，64 GB），驱动 6.3.31-V1.5.0a；STAR 20.02.007-R8 双精度 | Slurm | 每个 shell 都要 `source env.sh`；QOS 限制见 2.1 |
| RTX PRO 6000 工作站（node01，用户 ybc） | 4 × RTX PRO 6000 Blackwell，驱动 590.48；STAR 2606（21.04.007）双精度 | 无（`--scheduler manual`） | 仓库 `starccm/` 包会遮蔽 STAR 自带模块，见 2.2 |
| NexGPU 租用容器 | 2 × RTX PRO 5000 Blackwell；STAR 21.04.007 在 `/workspace/Siemens/...` | 无 | root 运行需放开 OpenMPI，见 2.3 |
| A800 租用容器（曾被误称 H800） | 1 × A800-SXM4-80GB，18 CPU 配额 | 无 | 只有速度数据 |

agent 无法 SSH 到上述任何机器：由用户执行命令并把输出贴回来。

### 2.1 海光集群

固定路径：

```bash
PROJECT_DIR=/public/home/yanbochao/bc/generic_automation_v27_NS_RL100_PF_RULE_2
STAR_ROOT=/public/home/yanbochao/apprepo/starccmplus/20.02.007-glibc2.28_double
STARCCM_BIN=$STAR_ROOT/app/20.02.007-R8/STAR-CCM+20.02.007-R8/star/bin/starccm+
SIM_PATH=$PROJECT_DIR/cifu0.sim     # sha256 435a9155…bf04，不入库
```

Slurm 限制（2026-10-14 实测）：

- `DefMemPerCPU=3800M`：每核内存超过 3.8 GB 会被拒，按 CPU 数而不是 `--mem` 定规模
  （例如 128 GB 至少要 34 个 CPU）；
- `QOSMinGRES`：**任何作业**（包括纯 CPU）都必须至少申请 `--gres=dcu:1`；
- 交互用 `srun -n 1 -c N`；写成 `-n N` 会让 srun 起 N 份进程，导致内存不足（OOM）。

用户常用方式：在门户里开 STAR GUI 会话（作业名 `STARCCM_PLUS_GUI_<日期>`，8 DCU、128 CPU、
约 475 GB、3 天上限），在其中用 `nohup` 跑 `workflow.py ccm`。这个 shell 没有 `$SLURM_JOB_ID`，
用 `squeue -u $USER -w <节点>` 查；GUI 进程会触发“已有 STAR 进程”预检警告；**关闭 GUI 会话会杀掉求解**。

### 2.2 RTX PRO 6000 工作站

- `. ~/.config/starccm/env.sh` 设置 `$STARCCM_HOME` 和许可证；conda 环境 `ccm`。
- STAR 2606 的启动器会执行自带 python 的 `-m starccm`，当前目录是仓库根时会被仓库里的 `starccm/`
  包遮蔽（报 `No module named starccm.__main__`）。**变通方法**：`cd "$CASE_DIR"` 后用绝对路径调用
  `$REPO/scripts/workflow.py`，`--manifest-template` 也传绝对路径。
- 资格文件：`configs/ccm_gpu/qualification.rtxpro6000.json`（用户 2026-10-13 核验；同内容已收进仓库 `examples/ccm_gpu/qualification.rtxpro6000.json`，作为英伟达机器的底稿，见第 4 节）。
- SSH 别名 `Pro6000`（`~/.ssh/config`，用户 ybc）。用户允许时 agent 可以直接只读查看；短时间连接太多次会被服务器断开。

### 2.3 NexGPU PRO5000 容器

- 仓库 `/workspace/generic_automation_v27_NS_RL100_PF_RULE_2`；Python 环境 `/venv/ccm`（默认 shell 激活的是 `/venv/main`）。
- 以 root 运行，启动前需要：
  `export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 PRTE_ALLOW_RUN_AS_ROOT=1 PRTE_ALLOW_RUN_AS_ROOT_CONFIRM=1`
- 每次 SSH 登录会自动接入同一个 tmux 会话 `ssh_tmux`，多个窗口共享输入；`touch ~/.no_auto_tmux` 后重连可获得独立 shell。
- 同样需要 2.2 的 `cd "$CASE_DIR"` 变通方法。资格文件 `configs/ccm_gpu/qualification.rtxpro5000.json`（manual，卡数 [1,2]）。

### 2.4 固定后台启动与监控

工作站/租用容器统一使用 `nohup`，固定 `<case>/run_console.log` 和 `<case>/launcher.pid`，
STAR求解日志固定在 `<case>/raw_star/starccm_flow_control.log`。每个算例保存 `command_context.env` 和 `COMMANDS.md`；
后台启动、显式Case监控、一次只读快照、日志与PID命令统一见 [`COMMANDS.md`](COMMANDS.md) 第4节，准备方法见 AGENTS.md 第5.4节。
Pro6000已有独立部署的Python和源码路径，应把它们写入算例上下文；新终端加载上下文后使用固定命令，不重新拼路径。

`ccm-monitor` 使用 `COLUMNS=4096` 减少长命令截断，Ctrl+C只退出监控。后台启动PID不是求解完成证据。
Slurm的sbatch本身是后台提交；计算节点上的nohup仍受原资源分配/门户作业生命周期限制。

## 3. 海光集群逐步操作

| 步骤 | 在哪 | 做什么 | 频率 |
|---|---|---|---|
| 0 | 登录节点 | `git pull`、`bash scripts/setup_cluster_env.sh` | 首次 |
| 1 | 计算节点 | `.sim` 信息写入 manifest 模板（换 `.sim` 才做，见第 5 节） | 换模板 |
| 2 | 计算节点 + 用户本人 | 写资格文件（第 4 节） | 换节点型号/驱动/STAR/`.sim` |
| 3 | 登录节点 | `workflow.py actions` 生成动作表 | 每个算例 |
| 4–8 | 计算节点 | 申请分配 → 查卡空闲 → 激活环境 → dry-run → run | 每次 |
| 9 | 任意 | 监控与验收 | 每次 |

```bash
# 3. 生成动作表（每个算例一个新目录）
CASE_DIR=$PROJECT_DIR/runs/<工况>_$(date +%Y%m%d_%H%M)
python scripts/workflow.py actions --config <动作YAML> --output-dir "$CASE_DIR"

# 4. 申请 8 卡（N 与后面的 --np、auto:N:nomps 一致）。
#    按 2.1 的 QOS 规则写成 -n 1 -c <CPU数>；这一写法与 --scheduler slurm 预检的配合
#    尚未实测（未确认）。旧写法 --ntasks=8 --cpus-per-task=1 --mem=128G 会因超出 3.8 GB/核被拒。
#    也可以直接用门户 STAR GUI 会话（见 2.1）。
srun -p hx1hdnormal01 -N 1 -n 1 -c 32 --gres=dcu:8 --pty bash

# 5. 确认卡空闲：应输出 No KFD PIDs currently running!（预检不再拦截占用，必须人工把关）
hy-smi --showpids

# 6. 激活环境；source env.sh 必不可少，漏了会报 gfx908 LLVM 错误并以 134 退出
cd $PROJECT_DIR
module load anaconda3/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate py3.10
source $STAR_ROOT/scripts/env.sh
printenv HIP_COMGR_ARCH ROCBLAS_GPU_ARCHNAME      # 应为 gfx936

# 7. dry-run：gpu_execution.json 为 UNVERIFIED，argv 含 -gpgpu auto:8:nomps -require-gpgpu-compatibility -mpi openmpi
python scripts/workflow.py ccm \
  --schedule "$CASE_DIR/input/actuation_schedule.csv" --sim "$SIM_PATH" --out "$CASE_DIR/dry_run" \
  --starccm-path "$STARCCM_BIN" --region 区域 --time-step 1e-4 \
  --np 8 --compute-backend gpu --gpgpu auto:8:nomps --mpi-driver openmpi --execution-mode dry-run

# 8. 固定后台运行（只能在本次已有计算节点分配内；确认设备空闲后）
CCM_PYTHON="$(command -v python)"
nohup "$CCM_PYTHON" -u "$PROJECT_DIR/scripts/workflow.py" ccm \
  --schedule "$CASE_DIR/input/actuation_schedule.csv" --sim "$SIM_PATH" --out "$CASE_DIR/raw_star" \
  --starccm-path "$STARCCM_BIN" --region 区域 --time-step 1e-4 \
  --scheduler slurm --slurm-job-id "$SLURM_JOB_ID" \
  --np 8 --compute-backend gpu --gpgpu auto:8:nomps --mpi-driver openmpi \
  --gpu-qualification "$PROJECT_DIR/configs/ccm_gpu/qualification.hygon.json" --execution-mode run \
  < /dev/null > "$CASE_DIR/run_console.log" 2>&1 &
printf '%s\n' "$!" > "$CASE_DIR/launcher.pid"
```

参数要点：`--np` 必须等于卡数（1 卡 1 rank）；`:nomps` 不能省；卡数必须在资格文件
`approved_gpu_counts` 里；`--out` 必须是新目录（已有结果会报 `OUTPUT_REUSE_FORBIDDEN`，不要删旧证据）。

```bash
# 9. 监控
COLUMNS=4096 "$CCM_PYTHON" "$PROJECT_DIR/scripts/workflow.py" ccm-monitor --out "$CASE_DIR" --interval 1
COLUMNS=4096 "$CCM_PYTHON" "$PROJECT_DIR/scripts/workflow.py" ccm-monitor --out "$CASE_DIR" --once
tail -n 40 -f "$CASE_DIR/run_console.log"
tail -n 40 -f "$CASE_DIR/raw_star/starccm_flow_control.log"
watch -n 2 hy-smi                                                # HCU%/VRAM% 只作辅助观察
python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print(r['state'],r.get('failure_code'),r.get('actual_backend'))" "$CASE_DIR/raw_star/gpu_execution.json"
```

被预检拦下（`BLOCKED`）的目录没有 `case_manifest.yaml`，`ccm-status` 会报错，此时直接读 `gpu_execution.json`。

## 4. 资格文件（qualification）

### 4.1 它是什么、什么时候要写

- 资格文件是一份 JSON，声明“这台机器 + 这版 STAR + 这份 `.sim` 允许用 GPU 跑”。`--compute-backend gpu --execution-mode run`
  必须用 `--gpu-qualification <文件>` 指定它；`dry-run` 不读它。
- 每次真实运行都会**完整重新校验**：先查格式（`starccm/runtime/gpu_qualification.py`），再在预检里拿本机实时信息逐项比对
  （`starccm/runtime/gpu_preflight.py`）。任何一项不符就 `BLOCKED`，不会启动 STAR。
- **一台机器一份**，推荐用 4.3 的 `ccm-qualify` 生成到新的 `runs/_evidence/qualification_.../qualification.json`。已有人工文件也可继续显式引用；每换一台机器都要生成或核验新的配置；
  同一台机器只要 STAR、驱动、`.sim` 不变，就可以一直用。
- JSON 里**不能加注释或自定义字段**（如 `"_comment"`），未知字段会被直接拒绝。说明文字写进 `match_rule`、`evidence`、`source` 这些字符串字段里。

### 4.2 英伟达机器：以 PRO 6000 现用文件为基准

[`examples/ccm_gpu/qualification.rtxpro6000.json`](../examples/ccm_gpu/qualification.rtxpro6000.json) 是 PRO 6000 工作站上
**以实际在用、用户 2026-10-13 亲自核验过的文件为底稿**；2026-10-31 仅补入现有 manifest 记录的 cifu0 模板哈希，
未改变六项人工核验结论、核验人和日期。格式校验通过：

```json
{
  "schema_version": "ccm_gpu_qualification_v1",
  "reviewed_at": "2026-10-13",
  "reviewer": "Yan Bochao",
  "star_release": "2606",
  "star_build": "21.04.007",
  "precision": "double",
  "documentation": [
    {
      "title": "starccm+ -help (Simcenter STAR-CCM+ 2606 Build 21.04.007)",
      "build": "21.04.007",
      "chapter": "-gpgpu / -require-gpgpu-compatibility / -mpi 选项说明",
      "source": "runs/_evidence/rtxpro6000.txt",
      "sha256": null
    }
  ],
  "approved_platforms": [
    {
      "os": "Linux",
      "os_id": "ubuntu",
      "cpu_arch": "x86_64",
      "gpu_vendor": "nvidia",
      "gpu_model": "RTX PRO 6000 Blackwell Server Edition",
      "match_rule": "os/cpu_arch 精确相等；gpu_model 为 nvidia-smi 设备名子串；4 卡同型号",
      "driver_requirement": ">=590.48.01",
      "evidence": "runs/_evidence/rtxpro6000.txt 与 nvidia-smi 实测（2026-10-13）"
    }
  ],
  "approved_launch": {
    "mode": "native",
    "identity": "/home/ybc/apps/Siemens/21.04.007-R8/STAR-CCM+21.04.007-R8/star/bin/starccm+",
    "identity_sha256": null,
    "scheduler": "manual",
    "mpi": "openmpi",
    "mpi_version": "5.0.9-cda-002",
    "launch_method": "独占工作站本机启动，无 machinefile",
    "approved_ranks_per_gpu": 1,
    "approved_gpu_counts": [1, 2, 3, 4],
    "mps_policy": "disabled",
    "single_node_only": true,
    "gpu_count_source": "manual 独占服务器，按 nvidia-smi 实测 4 卡"
  },
  "sim_review": {
    "sim_sha256": "435a91557dccbbb5ab93129ada3056367d0d9a7e9d3bf5717919b96fb8abbf04",
    "items": [
      {"name": "Implicit Unsteady",       "kind": "solver", "status": "compatible", "source": "Yan Bochao 于 2026-10-13 人工核验确认可用；模型清单与老集群 cifu0.sim 资格文件一致；2606 文档章节未记录"},
      {"name": "Segregated Flow",         "kind": "model",  "status": "compatible", "source": "（同上）"},
      {"name": "Segregated Fluid Energy", "kind": "model",  "status": "compatible", "source": "（同上）"},
      {"name": "K-Omega Turbulence",      "kind": "model",  "status": "compatible", "source": "（同上）"},
      {"name": "Gas density model",       "kind": "model",  "status": "compatible", "source": "（同上）"},
      {"name": "Motion",                  "kind": "motion", "status": "compatible", "source": "（同上）"}
    ]
  },
  "required_flags": {
    "gpgpu_flag": "-gpgpu",
    "strict_compatibility_flag": "-require-gpgpu-compatibility"
  }
}
```

（为了便于阅读，这里把 `sim_review` 压成了每项一行，后 5 项的 `source` 缩写成“同上”；原文件中每项写的是完整句子。）

当时那台机器的实测值，对照着看哪个字段来自哪里：

```text
$ starccm+ -version
Simcenter STAR-CCM+ 2606 Build 21.04.007 (linux-x86_64-2.28/clang20.1-r8 Double Precision)
$ uname -srm
Linux 6.8.0-90-generic x86_64
$ grep '^ID=' /etc/os-release
ID=ubuntu
$ nvidia-smi --query-gpu=index,name,driver_version,mig.mode.current --format=csv,noheader
0, NVIDIA RTX PRO 6000 Blackwell Server Edition, 590.48.01, Disabled      （共 4 行）
$ ls <STAR 安装目录>/mpi/openmpi/
5.0.9-cda-002
```

### 4.3 换机器：自动生成资格文件（推荐）

在目标机器代码和 STAR 安装就绪后，用统一入口执行**只读诊断**。下面沿用 `AGENTS.md` 5.2 已确认的
`STARCCM_BIN` 和 `SIM`，不申请作业、不启动求解、不接触许可证文件：

```bash
python scripts/workflow.py ccm-qualify --starccm-path "$STARCCM_BIN" --sim "$SIM"
```

默认底稿和输出位置由仓库绝对路径确定，与当前 shell 的目录无关。输出为
`runs/_evidence/qualification_<时间>_<唯一后缀>/`，包含：

| 文件 | 内容 |
|---|---|
| `qualification.json` | 通过现有 loader 校验的 `ccm_gpu_qualification_v1` 试跑配置 |
| `evidence.json` | 探测时间、底稿路径/哈希、筛选后的版本/系统/设备/驱动/MPI/调度事实；不保存诊断原文或环境变量 |
| `AGENT_HANDOFF.md` | 人工核验来源、生成边界和下一步 |

命令打印资格文件**绝对路径**和版本、设备、节点卡数、人工核验来源；将路径保存为 `$QUALIFICATION`，
原 `ccm` 命令继续使用 `--gpu-qualification "$QUALIFICATION"`。已有输出目录一律拒绝覆盖；探测或写入失败不会留下
可运行的 `qualification.json`。失败只提供类别说明，原始诊断 stdout/stderr 不落盘或回显。

可选参数：

| 参数 | 用途 |
|---|---|
| `--base` | 指定已人工核验的底稿；默认仓库 PRO6000 示例 |
| `--output-dir` | 指定不存在的新目录 |
| `--scheduler manual` / `slurm` | 默认只根据当前 `SLURM_JOB_ID` 判断；Slurm 必须有实际 RUNNING 单节点作业，且本机属于该分配 |
| `--mpi-dir` | bundled OpenMPI 多版本时，显式选择该 STAR 安装 `mpi/openmpi` 下的实际版本目录 |

**自动填写的内容与边界：**

- 在仓库外临时目录执行 STAR `-version`、`-help`、设备和系统诊断；每条诊断有超时，无 shell 拼接。
  只识别现有 NVIDIA `nvidia-smi` / 海光 `hy-smi` 诊断格式，不猜测其他厂商命令。
- 自动填写 Linux、CPU 架构、发行版、设备型号、驱动、节点设备数、STAR 身份、原生/容器标记和 scheduler。
  卡数为当前节点设备查询结果，不能解释为作业授予数或运行时可见数。
- 驱动约束为 `==` + 当前实测数字版本，**不是厂商最低版本声明**。海光 `6.3.31-V1.5.0a` 记录原串，
  按现有预检数值比较能力生成 `==6.3.31`。不同型号或驱动、混合厂商、MIG 未确认关闭均拒绝生成。
- MPI 版本按该 STAR 安装 `mpi/openmpi/<版本>/` 识别，须有可执行 `bin/mpirun`，支持版本目录直接包含、
  单层平台子目录和平台/编译器两层子目录；有界查找最多两层，不无限递归。
  2026-10-31 PRO6000 实际确认的路径为 `mpi/openmpi/5.0.9-cda-002/linux-x86_64-2.28/gnu11.2/bin/mpirun`。
  自动选择必须唯一；显式路径也须属于该安装，不会拿系统 MPI 或目录名猜测安装成功。
- Slurm 在已分配的计算节点环境执行，核对当前 RUNNING 作业、单节点和实际加速资源；不自动 `sbatch` / `srun`。
  不允许把已有作业上下文强制写成 manual。卡数、设备可见性、占用、MPI rank 和运行时资源限制继续由原预检核对。
- 保持单节点、每卡一个 rank、禁用 MPS 和严格兼容参数；不继承原站点的进程占用豁免列表。

**人工记录的继承条件：** 实际模板 SHA-256、完整 STAR build、发布号和精度必须与底稿一致。
保留原 `reviewer`、`reviewed_at`、`sim_review.items` 和 `documentation`，不把自动探测日期写成新的人工核验日期。
机器字段的生成证据说明这是试跑事实配置，不代表人工新增批准。底稿缺 `sim_review.sim_sha256`、含 `test_only`
（包括 false 标记）或未解决的模型项，以及版本/模板不匹配时，必须停止；按 4.4 完成核验后再用 `--base` 指定新底稿。
海光使用自己已核验的版本底稿，不能用默认 PRO6000 的 21.04.007 底稿替代 20.02.007。

2026-10-31 已在 Pro6000 的 STAR 2606 / 21.04.007、cifu0.sim 和 4 张 RTX PRO 6000 环境完成自动生成、动作表和 dry-run；
真机初次探测发现的 MPI 平台/编译器两层布局已修复。远端在 `COLUMNS=240` 下全仓 635 passed、14 skipped、1 个既有 warning。
用户要求 GPU 占用时仅做 dry-run，未启动真实求解，状态保持 `UNVERIFIED`；Slurm 真机生成仍未验证。
**生成成功不等于 PREFLIGHT_PASSED 或 GPU 求解通过**。因原远端工作区存在未提交改动，本次使用独立版本目录，
具体部署路径、失败现场和验证记录见本地 `artifacts/pro6000_qualification_deploy_20261031_trial01/AGENT_HANDOFF.md`。
原来的人工编辑流程仍可用于新版本/新模板，但核验人、日期和模型结论只能由真实核验产生。

### 4.4 `sim_review`：唯一需要人判断的部分

- 内容是 `cifu0.sim` 实际启用的求解器和物理模型。PRO 6000 文件里的 6 项是用户本人核验过的清单
  （Implicit Unsteady、Segregated Flow、Segregated Fluid Energy、K-Omega Turbulence、Gas density model、Motion）。
  海光集群 20.02 的运行日志里加载的模块与之对应：`SegregatedFlowModel/Solver`、`SegregatedFluidIsothermalModel`、
  `SstKwTurbModel`、`KwTurbSolver`、`MotionModel`。
- 自动复用这 6 项须严格满足 **同一份 `.sim` 的 SHA-256 + 相同完整 STAR build、发布号和精度**；生成器不会推断跨版本兼容。
- **换了 `.sim`，或 STAR 换了大版本**：必须由用户本人在 STAR GUI（Continua → Physics、Solvers）里重新核对，
  对照该版本的 GPU 支持说明确认后再写 `compatible`，`source` 里写清是谁、哪天、依据什么确认的。
  agent 可以先用只读宏导出清单交给用户核对（任何 `.sim` 都能用，不修改、不保存 `.sim`）：

  ```bash
  cd /tmp     # 不要在仓库根目录运行，避免 STAR 2606 的 starccm 模块被遮蔽（见 2.2）
  "$STARCCM_BIN" -batch "$REPO/examples/ccm_gpu/ListSimPhysics.java" -np 1 /abs/path/<模板>.sim > sim_physics.log 2>&1
  grep '^SIM_' sim_physics.log      # SIM_MODEL / SIM_SOLVER 行就是候选的 sim_review.items
  ```

  2026-10-20 在 PRO 6000 上用同样的宏核对另一份测试模板时，得到的是 `Three Dimensional`、`Gas`、`Segregated Flow`、`Ideal Gas`、
  `Segregated Fluid Isothermal`、`Implicit Unsteady`、`K-Omega Turbulence`、`SST (Menter) K-Omega`、`All y+ Wall Treatment` 等条目；
  用户确认后，那次运行写了一份专用资格文件，并在 Case 目录保存了 `user_confirmation.json`（确认时间、原话、模板 sha256）。
  已有运行日志时，也可以用 `grep -E "Loading module|Initialization of" <case>/raw_star/starccm_flow_control.log | sort -u` 粗看一遍。
- agent 不得代填 `compatible`。拿不准就写 `unknown`：运行会被拒绝，这正是这个检查的用途。不能为了通过检查去关闭物理模型。
- `kind` 只能取 `solver` / `model` / `interface` / `motion` / `report` / `derived_part` / `mesh`；`status` 只能取 `compatible` / `incompatible` / `unknown`。
  `sim_review.sim_sha256` 是自动生成时复用核验的必要依据，不要删除；原运行时预检行为保持不变。

### 4.5 海光集群的文件与英伟达的差别

海光从 `examples/ccm_gpu/qualification.hygon.example.json` 起步（或直接用集群上已有的 `configs/ccm_gpu/qualification.hygon.json`）。
2026-10-16 B06 运行实际使用的值（来自该次 `gpu_execution.json`）：

| 字段 | 海光值 |
|---|---|
| `star_release` / `star_build` | `2502` / `20.02.007`（`-version`：`Simcenter STAR-CCM+ 2502 Build 20.02.007 (linux-x86_64-2.28/clang17.0-r8 Double Precision)`） |
| `os_id` | `sugon` |
| `gpu_vendor` / `gpu_model` | `hygon` / `BW`（`hy-smi --showproductname` 的 Card Series；预检拿它去匹配 `C-3000 IC Design Co., Ltd. BW`） |
| `driver_requirement` | `>=6.3.31`（实测 `6.3.31-V1.5.0a`，只比较数值前缀） |
| `identity` | `/public/home/yanbochao/apprepo/starccmplus/20.02.007-glibc2.28_double/app/20.02.007-R8/STAR-CCM+20.02.007-R8/star/bin/starccm+` |
| `scheduler` | `slurm` |
| `mpi` / `mpi_version` | `openmpi` / `4.1.5-cda-003` |
| `approved_gpu_counts` | `[8]` |
| `gpu_count_source` | `scontrol show job -o 的 Gres/TRES 字段（gres/dcu）` |

### 4.6 被拒时看什么

| 报错 / 失败码 | 原因 |
|---|---|
| `QUALIFICATION_MISSING` | 没传 `--gpu-qualification`，或路径不存在 |
| `QUALIFICATION_INVALID: ...test_only=true` | 从 example 复制后没删 `"test_only": true` |
| `QUALIFICATION_INVALID: ...未知字段` | 加了注释字段或拼错字段名 |
| `QUALIFICATION_INVALID: reviewed_at ... 晚于今天` | 日期写错 |
| `QUALIFICATION_INVALID: driver_requirement 必须写成 '>=版本'` | 写了 `latest`、`590+` 之类 |
| `QUALIFICATION_INVALID: ...属于无限通配` | 平台字段写了 `*`、`any`、`unknown` |
| `QUALIFICATION_INVALID: sim_review 存在未确认或不兼容项` | 有一项不是 `compatible` |
| `STAR_VERSION_UNAVAILABLE` | 预检执行 `starccm+ -version` 失败：路径错了、没加载 STAR 环境或许可证（如没 `. ~/.config/starccm/env.sh`），或者在仓库根目录启动导致 2606 报 `No module named starccm.__main__`（2026-10-20 在 Pro6000 上真实出现过，改为在 Case 目录启动后解决） |
| `STAR_BUILD_MISMATCH` | `star_build` 不在 `-version` 输出里，检查 `--starccm-path` 是否指错版本 |
| `PLATFORM_NOT_APPROVED` | `os` / `cpu_arch` / `os_id` 不符，或 `gpu_model` 不是设备名子串，或驱动低于下限 |
| `LAUNCH_NOT_APPROVED` | 文件里写的 `scheduler` 与命令行的 `--scheduler` 不一致 |
| `GPU_COUNT_NOT_APPROVED` / `RANK_GPU_MISMATCH` | 卡数不在 `approved_gpu_counts` 里 / `--np` 不等于卡数 |
| `MIG_NOT_APPROVED` | `nvidia-smi` 显示 MIG 已启用（只接受 `Disabled`、`[N/A]`、`[Not Supported]`） |
| `GPU_DEVICE_UNAVAILABLE` | `CUDA_VISIBLE_DEVICES` 限制后可见卡数少于请求卡数 |

英伟达 manual 模式下默认用本机全部可见卡里的前 N 张；要指定具体哪几张，在运行前设置 `CUDA_VISIBLE_DEVICES`。
卡上已有其他进程时预检不会拦截，只记录在证据里，所以运行前请先用 `nvidia-smi` 人工确认卡是空闲的。

## 5. 换 `.sim` 模板

`ccm` 默认用 `configs/week4/case_manifest_template.yaml` 预填 `raw_star/case_manifest.yaml`；
其 `star:` 段（版本、sim 哈希、几何/网格指纹、`region_names`）供后续溯源。换模板时：

1. 把要更新的字段改回占位符 `待浩坤确认`（脚本只覆盖占位字段）；
2. 在能跑 STAR 的计算节点预览，再加 `--write` 写入：

```bash
python scripts/inspect_ccm_template.py --sim <new.sim> --out-dir runs/_inspect/<名字> \
  --starccm "$STARCCM_BIN" --np 8 --manifest configs/week4/case_manifest_template.yaml   # 预览
# 确认无误后同一命令加 --write；需要喷口几何时：CCM_SIM=<new.sim> sbatch scripts/inspect_ccm_geometry.slurm
```

模板必须满足：某个区域含 `J01`～`J24` 喷口边界（`cifu0.sim` 的区域名是 **`区域`**）；`JET01`～`JET24`
为底部受力面；瞬态求解；有 `total`、`drag`、`Pitch_Moment`、`Roll_Moment`、`Jet_Reaction_Z` 和六区力 report。
换模板后还要重新确认 `--region`、资格文件的 `sim_review.items`，并**补跑同模板、同时间步的无喷气参考**。

已知坏模板：`cifu-j0-ramp_v2002.sim`（集群 `~/bc/templates/cifu-j0/`，dt 5e-4）的无喷气算例
`runs/j0ramp_nojet_11s_dt5e-4_gpu8_20261014` 六区力以 0.33 Hz、±200–270 kN 同相振荡（约为 cifu0 的 120 倍），
出口回流，**不能作为参考**，在修好前不要在该模板上跑喷气算例。

## 6. 失败码

| 情况 | 结果 |
|---|---|
| 退出 0 但日志里无已登记的 GPU solver 句式 | `FAILED / GPU_EXECUTION_UNCONFIRMED`（当前所有真实运行都落在这里，见第 1 节） |
| 设备初始化成功但 solver 回退 CPU | `FAILED / CPU_FALLBACK_DETECTED` |
| 某张请求的卡缺执行证据 | `FAILED / GPU_DEVICE_EVIDENCE_MISSING` |
| 显存不足 | `FAILED / GPU_OUT_OF_MEMORY`（不自动减卡重试） |
| 物理模型不支持 GPU | `FAILED / GPU_MODEL_UNSUPPORTED` |
| STAR 非零退出 | `FAILED / STAR_NONZERO_EXIT`（保留真实退出码） |
| 启动失败 / Ctrl-C | `FAILED / LAUNCH_FAILED` / `FAILED / INTERRUPTED` |
| 步数不足或结果 `.sim` 缺失 | `FAILED / OUTPUTS_INCOMPLETE` |
| MIG 启用 / 分配卡数对不上 / 可见卡重复 | 预检 `BLOCKED / MIG_NOT_APPROVED` / `ALLOCATION_MISMATCH` / `GPU_DEVICE_UNAVAILABLE` |
| `--np` ≠ 卡数 / 卡数不在批准列表 | `RANK_GPU_MISMATCH` / `GPU_COUNT_NOT_APPROVED` |
| 平台或 STAR 版本不符 | `PLATFORM_NOT_APPROVED` / `STAR_BUILD_MISMATCH` |
| 输出目录已有结果 / 目录有锁 | `OUTPUT_REUSE_FORBIDDEN` / `GPU_LOCK_HELD` |
| dry-run 想覆盖真实结论 | `SIDECAR_OVERWRITE_FORBIDDEN` |
| 目标卡上有其他进程 | 不拦截，只记录 `device_occupancy.busy_overridden` |
| dry-run | `UNVERIFIED`，`actual_backend=unknown` |

优先级：OOM > 模型不支持 > CPU 回退 > 设备证据缺失 > 未确认。

常见现象：`LLVM ERROR: Missing device library for gfx908`、退出码 134 → 当前 shell 没有 `source env.sh`；
`Falling back to Intel MKL` 警告与崩溃无关；找不到 J01 等边界 → `--region` 写错。

## 7. 证据登记摘要

代码注释和测试里引用的 B-xx 编号含义（详细原始记录已存档，不入库）：

| 编号 | 内容 | 状态 |
|---|---|---|
| B-01 | `-gpgpu` / `-require-gpgpu-compatibility` 命令行语法 | 海光 20.02 上已被接受并跑通求解；未做完整官方核验 |
| B-02 | 官方 20.02 手册 GPU 支持矩阵 | 未取得 |
| B-03 | 目标节点设备与拓扑 | 海光已解除（2026-09-18，`hy-smi` 各字段实测；Slurm Gres 名为 `dcu`，只给 `AllocTRES=`） |
| B-04 | Slurm GPU 分配与可见性 | 海光单节点已实测可用 |
| B-05 | `.sim` 模型清单与 GPU 兼容性 | 由用户在资格文件 `sim_review` 中逐项确认 |
| B-06 | Java 宏在 20.02 下编译与导出 | 已在海光真机跑通 |
| B-07 | 真实脱敏 GPU 日志句式 | **未登记** → 所有运行判 `GPU_EXECUTION_UNCONFIRMED` |
| B-08 | GPU/CPU 物理数值容差 | 未冻结，未做 CPU/GPU 等价性对比 |
| B-09 | 站点 sbatch 示例 | 未编写（GPU 作业目前交互启动） |

## 8. 速度与价格（用户实测，dt=1e-4，每步 5 个内迭代）

| 配置 | s/步 | 价格 | 10 万步约耗时 | 10 万步约花费 |
|---|---:|---:|---:|---:|
| 4 × RTX PRO 6000 | 1.2–1.33 | ¥86.13/h | 33–37 h | ¥2,871 |
| 4 × RTX 5090 | 1.33 | ¥31.00/h | 37 h | ¥1,145 |
| 16 × RTX 3080 | 1.42 | ¥80/h | 39 h | ¥3,156 |
| 8 × 海光 BW | 约 1.4–2.4 | 集群 | 39–67 h | — |
| 8 × V100 | 1.66 | ¥26.68/h | 46 h | ¥1,233 |
| 4 × RTX 4090 | 1.8 | ¥26.68/h | 50 h | ¥1,334 |
| 8 × RTX 3080 | 2.17 | ¥40/h | 60 h | ¥2,411 |
| 2 × RTX 5090 / 2 × RTX PRO 6000 | 2.5 | ¥15.36/h / ¥37.35/h | 69 h | ¥1,067 / ¥2,594 |
| 2 × RTX PRO 5000 | 3.0 | ¥20.26/h | 83 h | ¥1,688 |
| 1 × H100 SXM | 3.1 | ¥23.35/h | 86 h | ¥2,010 |
| 4 × V100 | 3.34 | ¥8.84/h（用户实付约 ¥7/h） | 93 h | ¥820 |
| 1 × A800 80GB / 1 × RTX PRO 6000 | 5.0 | ¥5.59/h / ¥8.67/h | 139 h | ¥776 / ¥1,204 |
| 4 × RTX 3080 | 显存不足 | — | — | — |

规律：速度主要受显存带宽限制，不受 FP64 算力限制（PRO 6000 与 A800 单卡相当）。同型号卡数增加时
PRO 6000 近似线性；3080 从 8 卡到 16 卡只有约 76% 效率（可能跨节点，未确认）。生产首选 4 × PRO 6000；
新租卡建议显存 ≥80 GB 且带宽高。是否每次测速都用同一 `.sim` 未确认。

## 9. 直接吸气与 Task B 采数

### 9.1 原理与适用范围

2026-11-04 在 `cifu0.sim` 的 J02 上验证：保留 `Mass Flow Inlet` 边界类型、`Boundary-Normal`
流向和原物理模型，同一质量流量设定从 `+0.715 kg/s` 反号为 `−0.715 kg/s` 后，
原始边界实测通量持续反向。该工况支持通过负质量流量实现从计算域经 J02 流出的净流量。
这是直接规定抽气流量的边界条件，没有模拟实际抽气泵的能力限制；尚未验证其他喷口、其他模板、流量档或长期吸气稳定性。

本次使用 STAR 2606 / 21.04.007 双精度、node01 的物理 GPU 0/2/3、3 MPI ranks；
模板 SHA256 为 `435a91557dccbbb5ab93129ada3056367d0d9a7e9d3bf5717919b96fb8abbf04`。
两例分别加载同一原始模板，初始物理时间均为 0，不能串接对照的最终状态。

### 9.2 动作生成与实测验收

Task B 的 `explicit_timeline` 配置使用 `allow_suction: true` 接受负流量。
`JET=1` 表示喷口有非零流量，流量上限按各喷口幅值之和计算。
包含吸气的宏要求原边界为 `MassFlowBoundary`。采数逐行对照指令与实测的带符号流量，整理后保留吸气为负。
2026-11-12 的 `validation.sim` 吸气批次首先运行 J02 短脉冲，真实数据需通过求解与科学验收后才能用于训练。

下表记录 2026-11-04 独立物理试验时的接口状态。

**没有新增生产动作模式、CLI 子命令或启动器。现有 `workflow.py actions → ccm` 框架可以复用，
但目前不能在生产 YAML 中直接填负数并原样跑通。** 本次诊断只在独立试验目录内完成，共享代码和生产校验未改。

| 层 | 当前行为 | 对正式吸气接入的影响 |
|---|---|---|
| `actions` | `balanced_singlejet_pulses` 要求正的 `mass_flow_levels`；共同动作校验拒绝负质量流量，且 `JET=1` 要求流量 >0 | 生产负动作尚未开放，不能把本次诊断当作新增可用 YAML 配置 |
| 独立 CSV 校验器 | `JET=1` 同样要求正流量；关闭要求零 | 正式接入须明确定义带符号动作合同，保留关闭段零流量检查 |
| `ccm --schedule`、运行计划和宏 CSV 读取 | 有完整 `cmd_massflow_01..24` 时原样传递其数值，不截零、不按负号关闭；本次计划保留了 `−0.715` | 可以复用现有启动入口，不需要新增吸气启动器 |
| 生产宏 `applyMassFlow` | 向 `MassFlowRateProfile → ConstantScalarProfileMethod → quantity` 写值，单位 `kg/s` | 同一写入字段可接收正、负设定；不能用命令列冒充实际边界通量 |
| 生产宏边界处理 | 写流量前主动调用 `setBoundaryType(MassFlowBoundary.class)` | 正式支持“保留原边界类型”时，应先核验原类型，避免静默重设；本次诊断副本已这样处理，生产代码尚未修改 |
| 实测整理与评分 | 原始报告和标准打包后的通量符号口径不同，部分生产检查假设开启时为正 | 正式接入还需核对符号变换、开启判断和下游适用范围，不能仅放宽 YAML 校验 |

代码核查位置：`flow_control/excitation_patterns/balanced_pulses.py`、`common.py`、
`flow_control/generator/schedule_validator.py`、`flow_control/adapters/starccm_adapter.py`、
`starccm_runner.py`、`flow_control/star_ingest/star_export_reader.py`。

原模板质量流量方法实际为 `TimeTabularScalarProfileMethod`。
本机 STAR API 中 `profile.getMethod(ConstantScalarProfileMethod.class)` 会选择常数方法，
现有生产宏本就采用这一写法。两例诊断均沿用该质量流量输入方式，并记录方法转换及真实 SI 回读；
仅开启段 J02 的设定符号不同。没有反转流向选项，也没有关闭或替换物理模型。
首次诊断额外要求“原方法必须为常数”，在 0 步被自身保护拦截；修正后用新目录完成两例，原失败日志保留。

旧试验数据仅用于验证边界条件。后续正式采数沿用 `actions`、`ccm` 和既有监控入口，吸气策略须用新数据训练并验证。

### 9.3 试验协议与结果摘要

两例均为 `dt=1e-4 s`，前 50 步全关、中间 200 步仅 J02 开启、后 50 步全关，总长 0.03 s。
固定取全局第 151–250 步（开启段最后 100 步）计分。判据为反向至少 95/100 步、
平均幅值落在目标的 ±10%（0.6435–0.7865 kg/s）、关断回零、其他喷口关闭且无发散。
零通量容差为 `1e-8 kg/s`，沿用现有物理质检默认值，并由本次对照前 50 步核实，未事后放宽。

| 指标 | 吹气对照 | 反号例 |
|---|---:|---:|
| 开启设定值（kg/s） | +0.715 | −0.715 |
| 最后 100 步原始带符号平均通量（kg/s） | −0.7150000000 | +0.7151135246 |
| 平均幅值相对目标误差 | 约 0% | +0.0159% |
| 前、后各 50 步实测通量（kg/s） | 全部为 0 | 全部为 0 |
| 其他 23 口全程实测通量（kg/s） | 全部为 0 | 全部为 0 |
| 实际设定回读最大误差（kg/s） | 0 | 0 |
| STAR 退出码 / 完成步数 | 0 / 300 | 0 / 300 |

反号例相对吹气对应步的反向数为 **100/100**。方向按带符号实测值判断，没有先取绝对值；
本报告中吹气为负、吸气为正。两例原始输出和求解残差均有限，未见已知发散标记，
边界类型、流向、物理模型及质量流量之外的其他 profile 前后比对一致。

诊断新建 `taskA_raw_massflow_02`（`star.flow.MassFlowReport`），显式只选
`区域/减运算.Document.Document_Body.J02`，单位 `kg/s`，每物理步求解后读取一次。
该报告的带符号原始值写在 `raw_star/timeseries.csv` 的 `actual_massflow_02`；
每步求解前后还回读全部 24 口的真实设定，每例共 14400 条。
生产宏若复用已有 `actual_massflow_02` 报告，并不会重新核验其 parts 和单位，不能未经检查就套用上述报告身份。
历史模板快照的 `[0,0,1]` 法向是旧宏硬编码，不能替代实际 `FlowDirectionOption` 核查。

两例 Python 启动器均退出 1，原样 GPU 状态均为 `FAILED / GPU_EXECUTION_UNCONFIRMED`；
这是第 1 节所述的 GPU 自动证据限制，须与 STAR 退出 0 和本次通量诊断结果分别报告，不手改 sidecar。
模板加载日志还保留“在 non-recoverable error 后保存”的既有警告；未修复或覆盖原模板，结论限于本次实际完成的短时试验。
本次数据未并入 B53，也没有改变 ROM/RL 放行状态。

### 9.4 本地证据位置（不入库）

证据根目录：`runs/taskA_J02_direct_suction_20261104_094728_trial01/`。
这些文件只保留在求解机器，GitHub 上的说明不包含原始数据、诊断源码副本或 `.sim`：

- 汇总：`RESULTS.md`、`pair_summary.json`、`J02_step_evidence.csv`（600 行）、`J02_signed_flux.png`。
- 正式两例：`control_blow_retry01/`、`experiment_negative_retry01/`，各有 `COMMANDS.md`、
  `command_context.env`、`AGENT_HANDOFF.md`、`launcher.pid`、`launcher_exit_code.txt`、`run_console.log`。
- 各例 `raw_star/`：`timeseries.csv`、`diagnostic_setpoint_audit.csv`、
  `diagnostic_metadata_before.txt` / `diagnostic_metadata_after.txt`、`starccm_flow_control.log`、`gpu_execution.json`、最终 `.sim`。
- 实现与身份：`source_r2/`、`retry01_amendment.json`、`evidence/source_r2_sha256.json`、
  `evidence/final_raw_sha256.json`；原始 `control_blow/` 的 0 步失败记录未删除。
