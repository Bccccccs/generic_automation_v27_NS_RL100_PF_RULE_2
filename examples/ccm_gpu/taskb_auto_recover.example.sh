#!/usr/bin/env bash
# Task B 双 NVIDIA GPU 采数恢复范例。可按当前 CFD 批次修改参数。
# 通过 --batch、--plan、--out 指定已有批次、工况计划和新输出目录。
# 默认只盘点。确认资源和工况后，显式传入 --execute 才启动求解。
# 可用 --after-unit 和 --previous-out 在已知应用故障后接管旧服务。
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

exec "${TASKB_PYTHON:-python}" "$repo_root/scripts/workflow.py" taskB-collect \
    --auto-recover \
    --power-limit 250 \
    --retry-delay 600 \
    --max-retries 5 \
    --max-total-retries 20 \
    --max-no-progress 2 \
    "$@"
