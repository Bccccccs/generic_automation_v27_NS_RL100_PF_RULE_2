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


def _taskb_v3_refit(argv: list[str]) -> int:
    from flow_control.cli.taskb_v3_refit import main

    return main(argv)


def _taskb_v3_train(argv: list[str]) -> int:
    from flow_control.cli.taskb_v3 import train_main

    return train_main(argv)


def _taskb_v3_predict(argv: list[str]) -> int:
    from flow_control.cli.taskb_v3 import predict_main

    return predict_main(argv)


def _taskb_rom_compare(argv: list[str]) -> int:
    from flow_control.cli.taskb_rom_compare import main

    return main(argv)


def _taskb_background(argv: list[str]) -> int:
    from flow_control.cli.taskb_background import main

    return main(argv)


def _taskb_spatial24(argv: list[str]) -> int:
    from flow_control.cli.taskb_spatial24 import main

    return main(argv)


def _taskb_pair_memory(argv: list[str]) -> int:
    from flow_control.cli.taskb_pair_memory import main

    return main(argv)


def _taskb_pair_direction(argv: list[str]) -> int:
    from flow_control.cli.taskb_pair_direction import main

    return main(argv)


def _taskb_modal24(argv: list[str]) -> int:
    from flow_control.cli.taskb_modal24 import main
    return main(argv)


def _taskb_deep24(argv: list[str]) -> int:
    from flow_control.cli.taskb_deep24 import main

    return main(argv)


def _taskb_rom_forecast(argv: list[str]) -> int:
    from flow_control.cli.taskb_rom_forecast import main

    return main(argv)


def _taskb_v2_ssnn_train(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn_v2 import train_main

    return train_main(argv)


def _taskb_v2_ssnn_predict(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn_v2 import predict_main

    return predict_main(argv)


def _taskb_v2_ssnn_extend(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn_v2_extension import main

    return main(argv)


def _taskb_v2_b56_study(argv: list[str]) -> int:
    from flow_control.cli.taskb_b56_horizon import main

    return main(argv)


def _taskb_b56_train(argv: list[str]) -> int:
    from flow_control.cli.taskb_b56 import train_main

    return train_main(argv)


def _taskb_b56_predict(argv: list[str]) -> int:
    from flow_control.cli.taskb_b56 import predict_main

    return predict_main(argv)


def _taskb_ssnn_data(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn_data import main

    return main(argv)


def _taskb_ssnn_train(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn import train_main

    return train_main(argv)


def _taskb_ssnn_reproduce_provisional(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn_provisional import main

    return main(argv)


def _taskb_ssnn_refine(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn_refine import main
    return main(argv)


def _taskb_ssnn_predict(argv: list[str]) -> int:
    from flow_control.cli.taskb_ssnn import predict_main

    return predict_main(argv)


def _taskb_prepare(argv: list[str]) -> int:
    from flow_control.cli.taskb_prepare import main

    return main(argv)


def _taskb_inspect(argv: list[str]) -> int:
    from flow_control.cli.taskb_inspect import main

    return main(argv)


def _taskb_shorten_periodic(argv: list[str]) -> int:
    from flow_control.cli.taskb_revision import main

    return main(argv)


def _taskb_collect(argv: list[str]) -> int:
    from flow_control.cli.taskb_collect import main

    return main(argv)


def _taskb_sequence(argv: list[str]) -> int:
    from flow_control.cli.taskb_sequence import main

    return main(argv)


def _taskb_record_exit(argv: list[str]) -> int:
    from flow_control.cli.taskb_record_exit import main

    return main(argv)


def _taskb_test_gpus(argv: list[str]) -> int:
    from flow_control.cli.taskb_test_gpus import main

    return main(argv)


def _taskc_train(argv: list[str]) -> int:
    from flow_control.cli.taskc_train import main
    return main(argv)


def _taskc_v3_train(argv: list[str]) -> int:
    from flow_control.cli.taskc_v3_train import main

    return main(argv)


def _taskc_deep24(argv: list[str]) -> int:
    from flow_control.cli.taskc_deep24 import main

    return main(argv)


def _taskc_combo24(argv: list[str]) -> int:
    from flow_control.cli.taskc_combo24 import main

    return main(argv)


def _taskc_long_feedback(argv: list[str]) -> int:
    from flow_control.cli.taskc_long_feedback import main

    return main(argv)


def _taskc_long_reserve(argv: list[str]) -> int:
    from flow_control.cli.taskc_long_reserve import main

    return main(argv)


def _taskc_long_credit(argv: list[str]) -> int:
    from flow_control.cli.taskc_long_credit import main

    return main(argv)


def _taskc_long_uncapped(argv: list[str]) -> int:
    from flow_control.cli.taskc_long_uncapped import main

    return main(argv)


def _taskc_long_port_duration(argv: list[str]) -> int:
    from flow_control.cli.taskc_long_port_duration import main

    return main(argv)


def _taskc_long_variable_flow(argv: list[str]) -> int:
    from flow_control.cli.taskc_long_variable_flow import main

    return main(argv)


def _taskc_v3_combinations(argv: list[str]) -> int:
    from flow_control.cli.taskc_v3_combinations import main

    return main(argv)


def _taskc_reachability(argv: list[str]) -> int:
    from flow_control.cli.taskc_reachability import main

    return main(argv)


def _taskc_replay(argv: list[str]) -> int:
    from flow_control.cli.taskc_replay import main
    return main(argv)


def _taskc_smoke(argv: list[str]) -> int:
    from flow_control.cli.taskc_smoke import main

    return main(argv)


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
    "taskB-background": ("从启动前六区力历史预测全关背景并做时间留出评估", _taskb_background),
    "taskB-spatial24": ("实测几何的24路喷吸至六区力网络，训练、整口验证与命令回放", _taskb_spatial24),
    "taskB-pair-memory": ("复放双口时序交互修正与恢复衰减", _taskb_pair_memory),
    "taskB-pair-direction": ("复放双口喷吸交互响应与减振方向", _taskb_pair_direction),
    "taskB-modal24": ("固定极点与跨口二次读出的六区升力模型", _taskb_modal24),
    "taskB-deep24": ("24 路喷吸的深层残差、空间注意力训练与六区力预测", _taskb_deep24),
    "taskC-deep24-feedback": ("冻结24路代理，随机起步学习两次决策并检验反馈减振", _taskc_deep24),
    "taskC-combo24-gpu": ("双卡筛选24口喷吸组合，训练两槽反馈策略并比较等预算随机搜索", _taskc_combo24),
    "taskC-long-feedback": ("双卡训练100槽反馈及时钟策略，按10.3秒整窗合力波动在快代理上评分", _taskc_long_feedback),
    "taskC-long-reserve": ("配对训练自由用气和前50槽限额的100槽反馈策略", _taskc_long_reserve),
    "taskC-long-credit": ("配对训练自由用气的100槽反馈策略，比较GAE λ=0.90与1.00", _taskc_long_credit),
    "taskC-long-uncapped": ("训练无累计气量约束的100槽反馈策略，分别统计喷气和吸气量", _taskc_long_uncapped),
    "taskC-long-port-duration": ("冻结局部模型的喷口与时长全扫、长程策略训练及原生复核", _taskc_long_port_duration),
    "taskC-long-variable-flow": ("持续保持不限槽，配对训练24口单口连续流量与既有离散档位策略", _taskc_long_variable_flow),
    "taskC-v3-combinations": ("扩域喷吸组合、合法掩码DQN和束搜索对照", _taskc_v3_combinations),
    "taskC-v3-train": ("冻结v3单目标RMS因果DQN、完整枚举与独立噪声对照", _taskc_v3_train),
    "taskC-reachability": ("CPU冻结旧B54四槽动作可达性审计", _taskc_reachability),
    "taskC-train": ("CPU冻结旧B54有限动作DQN试训", _taskc_train),
    "taskC-replay": ("冻结旧 B54 历史回放与环境转换核验，不训练", _taskc_replay),
    "taskC-smoke": ("CPU 合成线性系统环境与三类基线软件冒烟，不训练策略", _taskc_smoke),
    "taskB-shorten-periodic": ("在新目录准备2秒周期工况及队列修订，不启动求解", _taskb_shorten_periodic),
    "taskB-v3-refit": ("按完整采数计划重训冻结设计的 v3 代理", _taskb_v3_refit),
    "taskB-v3-train": ("分阶段拟合与冻结 Task B v3 概率残差", _taskb_v3_train),
    "taskB-v3-predict": ("从纯命令生成原生六区均值和概率粒子", _taskb_v3_predict),
    "taskB-rom-compare": ("用开放开发工况比较有符号响应核、ARX、多口修正及冻结 v3", _taskb_rom_compare),
    "taskB-rom-forecast": ("为共同0.6秒初态的新动作锁定纯命令响应预测", _taskb_rom_forecast),
    "taskB-v2-ssnn-train": ("配对对照固定和可学习阻尼 SS-NN 及分段损失", _taskb_v2_ssnn_train),
    "taskB-v2-ssnn-predict": ("从动作表重载 Task B v2 SS-NN 冻结候选", _taskb_v2_ssnn_predict),
    "taskB-v2-ssnn-extend": ("在增量训练版等预算重训 SS-NN 匹配对照", _taskb_v2_ssnn_extend),
    "taskB-v2-b56-study": ("Task B v2 原生步长 B56 梯度时域对照", _taskb_v2_b56_study),
    "taskB-b56-train": ("单机 CPU 拟合 Task B 原生步长概率集成", _taskb_b56_train),
    "taskB-b56-predict": ("从带符号命令滚动预测 Task B 六区力及条件不确定性", _taskb_b56_predict),
    "taskB-ssnn-data": ("只读审计 Task B 采数并导出 SS-NN 训练开发数据", _taskb_ssnn_data),
    "taskB-ssnn-train": ("CPU 拟合 Task B 六区 SS-NN、ARX 和喷吸脉冲响应模型", _taskb_ssnn_train),
    "taskB-ssnn-reproduce-provisional": ("用独立目录复现 Task B trial06 的临时 SS-NN 试训",
                                        _taskb_ssnn_reproduce_provisional),
    "taskB-ssnn-refine": ("在固定开发划分上续训状态空间代理", _taskb_ssnn_refine),
    "taskB-ssnn-predict": ("从六路动作表滚动预测六区 ΔFz 与绝对 Fz", _taskb_ssnn_predict),
    "taskB-collect": ("复用完整结果与索引断点；先采数后合并，失败停止", _taskb_collect),
    "taskB-test-gpus": ("GPU1→GPU0单卡串行短程对照，严格空闲检查并记录温度功耗", _taskb_test_gpus),
    "taskB-record-exit": ("记录systemd服务退出结果/信号；不改写GPU证据", _taskb_record_exit),
    "taskB-sequence": ("当前初态家族串行采数；前缀和先导验收后推进，失败停止", _taskb_sequence),
    "taskB-inspect": ("导出新模板物理模型/区域/初场清单；默认只生成只读宏", _taskb_inspect),
    "taskB-prepare": ("准备 Task B 全部动作、配对关系与离线 dry-run；不启动求解", _taskb_prepare),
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
