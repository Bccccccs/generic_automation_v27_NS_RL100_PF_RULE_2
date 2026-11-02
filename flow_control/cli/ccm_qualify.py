"""只读探测当前节点，继承已核验模板的 GPU 试跑资格。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from starccm.runtime.gpu_qualification import load_gpu_qualification
from starccm.runtime.gpu_qualification_generator import DEFAULT_BASE, generate_gpu_qualification


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 GPU 资格文件；不申请资源或启动求解，不替代人工模板核验和运行时预检")
    parser.add_argument("--starccm-path", type=Path, required=True, help="本机 STAR 可执行文件路径")
    parser.add_argument("--sim", type=Path, required=True, help="本机已核验模板路径（生成时核对 SHA-256）")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE, help="已人工核验的底稿，默认仓库 PRO6000 示例")
    parser.add_argument("--output-dir", type=Path, help="不存在的新目录；默认仓库 runs/_evidence 下唯一目录")
    parser.add_argument("--scheduler", choices=("manual", "slurm"), help="默认仅根据 SLURM_JOB_ID 推断；Slurm 必须在实际计算节点作业内执行")
    parser.add_argument("--mpi-dir", type=Path, help="STAR 安装 mpi/openmpi 下实际版本目录；仅用于目录缺省不唯一时")
    args = parser.parse_args(argv)
    try:
        path = generate_gpu_qualification(
            starccm_path=args.starccm_path, sim_path=args.sim, base_path=args.base,
            output_dir=args.output_dir, scheduler=args.scheduler, mpi_dir=args.mpi_dir,
        )
        qualification = load_gpu_qualification(path)
    except (ValueError, OSError) as exc:
        # 生成器的 ValueError 已排除诊断原文；OS 异常只显示类型，不输出路径附加内容。
        detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        print(f"资格生成失败：{detail}", file=sys.stderr)
        return 2
    platform = qualification["approved_platforms"][0]
    launch = qualification["approved_launch"]
    print(f"资格文件：{path}")
    print(f"STAR {qualification['star_release']} / {qualification['star_build']} / {qualification['precision']}；{platform['gpu_vendor']} {platform['gpu_model']}；当前节点 {max(launch['approved_gpu_counts'])} 卡；{launch['scheduler']}")
    print(f"人工核验来源：{args.base.expanduser().resolve()}；{qualification['reviewer']} / {qualification['reviewed_at']}（原样保留）")
    print("试跑配置已生成；实际资源分配、可见性、占用及 MPI rank 仍需原运行时预检，未验证真实 GPU 求解。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
