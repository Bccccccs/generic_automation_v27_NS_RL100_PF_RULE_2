#!/usr/bin/env python3
"""喷气流程唯一启动入口。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _actions(argv: list[str]) -> int:
    from flow_control.generator.schedule_generator import main

    original = sys.argv
    try:
        sys.argv = ["workflow.py actions", *argv]
        main()
    finally:
        sys.argv = original
    return 0


def _mock(argv: list[str]) -> int:
    from flow_control.cli.run_mock_dynamic24x6 import main

    return main(argv)


def _ccm(argv: list[str]) -> int:
    from flow_control.cli.run_starccm import main

    return main(argv)


def _ccm_status(argv: list[str]) -> int:
    from flow_control.cli.ccm_status import main

    return main(argv)


def _ccm_monitor(argv: list[str]) -> int:
    from flow_control.cli.ccm_monitor import main

    return main(argv)


def _ccm_qualify(argv: list[str]) -> int:
    from flow_control.cli.ccm_qualify import main

    return main(argv)


def _organize(argv: list[str]) -> int:
    from flow_control.cli.organize_outputs import main

    return main(argv)


def _check(argv: list[str]) -> int:
    from flow_control.cli.check_case import main

    return main(argv)


def _figures(argv: list[str]) -> int:
    from flow_control.cli.generate_figures import main

    return main(argv)


def _train_residual_rom(argv: list[str]) -> int:
    from flow_control.rom.train_residual_rom import main

    return main(argv)


def _train_probabilistic_rom(argv: list[str]) -> int:
    from flow_control.rom.train_probabilistic_rom import main
    return main(argv)


def _evaluate_probabilistic_rom(argv: list[str]) -> int:
    from flow_control.rom.evaluate_probabilistic_rom import main
    return main(argv)


COMMANDS: dict[str, tuple[str, Callable[[list[str]], int]]] = {
    "train-probabilistic-rom": ("本地训练 B56 概率集成模型", _train_probabilistic_rom),
    "evaluate-probabilistic-rom": ("离线评估 B56 并比较基线", _evaluate_probabilistic_rom),
    "train-residual-rom": ("训练 B54 ARX 的非线性残差网络并独立验证", _train_residual_rom),
    "actions": ("根据 YAML 生成动作表", _actions),
    "mock": ("对动作输入运行 MockDynamic24x6", _mock),
    "ccm": ("生成宏、运行 STAR-CCM+ 或打包/校验已有结果", _ccm),
    "ccm-status": ("查看 STAR-CCM+ 的 Slurm、MPI、Step 和错误状态", _ccm_status),
    "ccm-monitor": ("每秒只读刷新 STAR 求解速度、进度和本机进程", _ccm_monitor),
    "ccm-qualify": ("只读探测当前节点并生成 GPU 试跑资格文件", _ccm_qualify),
    "organize": ("将 CCM 输出整理为标准 Case", _organize),
    "check": ("执行质量检查并生成诊断 PNG", _check),
    "figures": ("根据标准 Case 生成 5 张 SVG 汇总图", _figures),
}


def _print_help() -> None:
    print("usage: python scripts/workflow.py <command> [options]\n")
    print("commands:")
    for name, (description, _) in COMMANDS.items():
        print(f"  {name:10s} {description}")
    print("\nUse 'python scripts/workflow.py <command> --help' for command options.")


def _print_unknown_command_error(command: str) -> None:
    print(f"\nerror: unknown command {command!r}", file=sys.stderr)
    if command.startswith("-"):
        print(
            "hint: options must follow a command; for example:\n"
            "  python scripts/workflow.py actions --config <actions.yaml> "
            "--output-dir <case-dir>",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    values = list(sys.argv[1:] if argv is None else argv)
    if not values or values[0] in {"-h", "--help"}:
        _print_help()
        return 0
    command = values.pop(0)
    if command not in COMMANDS:
        _print_help()
        _print_unknown_command_error(command)
        return 2
    return COMMANDS[command][1](values)


if __name__ == "__main__":
    raise SystemExit(main())
