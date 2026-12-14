"""Tank Trouble 车手训练与对照评估"""

import argparse
from datetime import datetime
from io import TextIOWrapper
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Literal, overload

ROOT = Path(__file__).resolve().parent


def default_game():
    if os.getenv("GAME"):
        return Path(os.environ["GAME"])
    parent = Path(__file__).resolve().parent.parent
    sibling = parent / "Tank-Trouble"
    if (sibling / "TankGame.csproj").is_file():
        return sibling
    return parent.parent / "Development" / "Tank-Trouble"


def default_godot():
    if os.getenv("GODOT"):
        return os.environ["GODOT"]
    if sys.platform == "darwin" and not shutil.which("godot"):
        bundle = Path("/Applications/Godot_mono.app/Contents/MacOS/Godot")
        if bundle.is_file():
            return str(bundle)
    if sys.platform == "win32" and not shutil.which("godot"):
        root = Path(os.getenv("ProgramFiles", "C:/Program Files"))
        for parent in (root, Path(Path(__file__).resolve().anchor) / "Program Files"):
            for exe in Path(parent).glob("Godot*mono*/Godot*mono*console.exe"):
                return str(exe)
    return "godot"


def say(*args):
    print(*args, file=sys.stderr, flush=True)


def models():
    paths = [
        *ROOT.glob("models/*/driver.onnx"),
        *ROOT.glob("runs/*/driver.onnx"),
        *ROOT.glob("runs/*/experiment/playtest/*.onnx"),
        *ROOT.glob("runs/*/experiment/train/driver.onnx"),
    ]
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


def ask(label, default=""):
    print(f"{label}  ", end="", file=sys.stderr, flush=True)
    value = input().strip() or default
    if value.lower() == "q":
        raise SystemExit(0)
    return value


@overload
def choose_model(label: str, choices: list[Path], *, bot: Literal[False] = False) -> str: ...


@overload
def choose_model(label: str, choices: list[Path], *, bot: Literal[True]) -> str | None: ...


def choose_model(label: str, choices: list[Path], *, bot: bool = False) -> str | None:
    while True:
        value = ask(label + (" [0 困难电脑]" if bot else ""), "0" if bot else "")
        if bot and value == "0":
            return None
        if value.isdecimal() and 1 <= int(value) <= len(choices):
            return str(choices[int(value) - 1])
        path = Path(value.strip("\"'")).expanduser()
        if path.is_file() and path.suffix.lower() == ".onnx":
            return str(path)
        say("请输入列表中的编号，或拖入一个 .onnx 文件。")


def select_task():
    if os.name != "nt" or os.environ.get("TERM") == "dumb":
        return ask("选择任务 [1]", "1")
    import msvcrt

    labels = ["快速检查", "从零训练", "评估模型", "同图对照"]
    index = 0
    while True:
        print(
            f"\r  ↑ ↓ 或数字选择，回车确认   [{index+1}] {labels[index]}  ",
            file=sys.stderr,
            end="",
            flush=True,
        )
        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            index = (index + {"H": -1, "P": 1}.get(msvcrt.getwch(), 0)) % len(labels)
        elif key in "1234":
            index = int(key) - 1
        elif key == "\r":
            say()
            return str(index + 1)
        elif key.lower() in ("q", "\x1b", "\x03"):
            say()
            raise SystemExit(0)


def number(label, default, minimum=1):
    while True:
        value = ask(f"{label} [{default}]", str(default))
        if value.isdecimal() and len(value) <= 10 and int(value) >= minimum:
            return int(value)
        say(f"请输入不小于 {minimum} 的整数。")


def menu():
    while True:
        say("\n  Tank Trouble   /   车手训练\n")
        say("  1   快速检查      114 场采样，验证完整流程")
        say("  2   从零训练      7,080 场采样，导出可试玩模型")
        say("  3   评估模型      对战困难电脑或指定车手")
        say("  4   同图对照      两个模型分别挑战同一对手")
        say("\n  回车使用默认值，输入 q 退出。")
        key = select_task()
        if key not in ("1", "2", "3", "4"):
            continue
        argv = [["train", "--quick"], ["train"], ["eval"], ["compare"]][int(key) - 1]
        if key in ("3", "4"):
            choices = models()[:15]
            say("\n  请选择模型编号，或直接粘贴文件路径")
            for i, path in enumerate(choices, 1):
                say(f"  {i:2}   {path.relative_to(ROOT)}")
            argv.append(choose_model("待测模型", choices))
            if key == "4":
                while True:
                    other = choose_model("参照模型", choices)
                    if not Path(argv[1]).samefile(other):
                        argv.append(other)
                        break
                    say("请选择另一个参照模型。")
            opponent = choose_model(
                "共同对手" if key == "4" else "对手", choices, bot=True
            )
            if opponent:
                argv.extend(["--opponent", opponent])
        pairs, workers, seed = (1 if key == "1" else 48), 4, 181_000_000
        while True:
            count = pairs * (8 if key == "4" else 4)
            say(
                f"\n  经典和道具各 {pairs} 张图，交换座位，共评估 {count} 场，使用 {workers} 个并行进程"
            )
            command = argv + ["--pairs", str(pairs), "--workers", str(workers)]
            if seed != 181_000_000:
                command.extend(["--seed", str(seed)])
            short = [
                (
                    str(Path(arg).relative_to(ROOT))
                    if Path(arg).is_relative_to(ROOT)
                    else arg
                )
                for arg in command
            ]
            preview = (
                subprocess.list2cmdline(short) if os.name == "nt" else shlex.join(short)
            )
            launcher = r".\train.cmd" if os.name == "nt" else "./train.sh"
            say(f"  下次可直接运行  {launcher} {preview}")
            action = ask("[回车] 开始    [m] 修改设置    [b] 返回    [q] 退出").lower()
            if not action:
                return command
            if action == "b":
                break
            if action == "m":
                pairs = number("每模式地图数", pairs)
                workers = number("并行进程", workers)
                seed = number("基础种子", seed, 0)


def parse(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例
  python train.py train --quick
  python train.py train
  python train.py eval models/v0.2.0/driver.onnx --pairs 8
  python train.py compare a.onnx b.onnx --opponent c.onnx --json

不带参数打开交互菜单。脚本中请明确写出任务。""",
    )
    parser.add_argument(
        "task",
        nargs="?",
        choices=["train", "eval", "compare", "list"],
        default="train",
        help="从零训练 / 评估 / 同图对照 / 列出模型",
    )
    parser.add_argument(
        "models",
        nargs="*",
        type=Path,
        metavar="ONNX",
        help="评估给一个模型，对照给两个",
    )
    parser.add_argument(
        "--no-input", action="store_true", help="禁用交互，需明确指定任务"
    )
    parser.add_argument("--quick", action="store_true", help="缩小训练预算，仅检查流程")
    parser.add_argument("--eval-only", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--opponent", type=Path, help="评估对手的 ONNX，默认困难电脑")
    parser.add_argument(
        "--seed",
        type=int,
        default=181_000_000,
        help="基础种子，评估从该值加 500000 开始",
    )
    parser.add_argument(
        "--pairs", type=int, help="每模式种子数，默认 48，快速检查默认 1"
    )
    parser.add_argument(
        "-j", "--workers", type=int, default=4, help="并行 Godot 进程数，默认 4"
    )
    parser.add_argument(
        "--target-kl", type=float, help="训练时可选的 PPO 每轮 KL 早停阈值，默认关闭"
    )
    parser.add_argument(
        "--timeout", type=int, default=3600, help="每批超时秒数，默认 3600"
    )
    parser.add_argument(
        "--game", type=Path, default=default_game(), help="Tank-Trouble 源码目录"
    )
    parser.add_argument(
        "--godot", default=default_godot(), help="Godot .NET 可执行文件"
    )
    parser.add_argument("--run", type=Path, help="新建输出目录，默认 runs/时间戳")
    parser.add_argument(
        "--json", action="store_true", help="标准输出只写 JSON，进度写入标准错误"
    )
    if argv and all(arg in ("--no-input", "--json") for arg in argv):
        parser.error("请指定 train、eval、compare 或 list")
    if not argv:
        if not all(s.isatty() for s in (sys.stdin, sys.stdout, sys.stderr)):
            parser.print_help()
            raise SystemExit(0)
        argv = menu()
    args = parser.parse_intermixed_args(argv)
    if args.eval_only:
        if args.task != "train" or args.models:
            parser.error("--eval-only 不能与其他评估任务同时使用")
        args.task, args.models = "eval", [args.eval_only]
    if len(args.models) != {"eval": 1, "compare": 2}.get(args.task, 0):
        parser.error(
            "eval 需要一个 ONNX，compare 需要两个。例如 python train.py compare a.onnx b.onnx"
        )
    if args.task == "list":
        return args
    if args.task != "train" and args.quick and not args.eval_only:
        parser.error("评估请用 --pairs 1 控制场数")
    if args.target_kl is not None and (
        args.task != "train" or not math.isfinite(args.target_kl) or args.target_kl <= 0
    ):
        parser.error("--target-kl 仅用于训练，需指定有限正数")
    args.combat, args.items, args.guard = (2, 2, 2) if args.quick else (120, 140, 100)
    if args.pairs is None:
        args.pairs = 1 if args.quick else 48
    if (
        min(args.pairs, args.workers, args.timeout) < 1
        or not 0 <= args.seed <= 2**31 - 500_000 - args.pairs
    ):
        parser.error(
            "地图数、并行数和超时必须为正整数，种子须落在非负 32 位有符号范围内并留出评估区间"
        )
    for path in [*args.models, args.opponent]:
        if path and (not path.is_file() or path.suffix.lower() != ".onnx"):
            parser.error(
                f"找不到 ONNX 文件 {path}，用 python train.py list 查看可用模型"
            )
    args.models = [p.resolve() for p in args.models]
    if len(args.models) == 2 and args.models[0].samefile(args.models[1]):
        parser.error("对照需要两个不同的模型")
    if args.opponent:
        args.opponent = args.opponent.resolve()
    args.game = args.game.resolve()
    args.run = (
        args.run or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    ).resolve()
    if not (args.game / "TankGame.csproj").is_file() or args.game in args.run.parents:
        parser.error("用 --game 指定游戏源码，输出目录须位于游戏目录之外")
    executable = shutil.which(args.godot)
    if not executable:
        parser.error("用 --godot 指定 Godot .NET 可执行文件")
    args.godot = str(Path(executable).resolve())
    if args.run.exists():
        parser.error(f"目录已存在 {args.run}，请换一个 --run 路径")
    return args


def main():
    args = parse(sys.argv[1:])
    if args.task == "list":
        paths = [str(p) for p in models()]
        print(
            json.dumps(paths)
            if args.json
            else "\n".join(paths) or "暂无模型，用 python train.py train 开始训练"
        )
        return
    say(f"输出目录  {args.run}")
    say(
        f"评估种子  {args.seed+500000}–{args.seed+499999+args.pairs}，每个模型 {args.pairs*4} 场"
    )
    from runner import run

    result = run(args)
    if args.json:
        print(json.dumps(result))
        return
    entries = result["models"] if "models" in result else {"模型": result}
    for name, scores in entries.items():
        print(f"\n{name}  {scores['path']}")
        for key, label in (("classic", "经典"), ("items", "道具")):
            row = scores[key]
            print(
                f"  {label}  {row['wins']:4} 胜  {row['losses']:4} 负  {row['draws']:4} 平   {row['win_rate']:.1%}"
            )
    if "delta_pp" in result:
        delta = result["delta_pp"]
        print(
            f"待测减参照（百分点）  经典 {delta['classic']:+.2f}  道具 {delta['items']:+.2f}"
        )
    print(f"结果  {args.run/'summary.json'}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, TextIOWrapper) and not stream.isatty():
            stream.reconfigure(encoding="utf-8")
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        say("\n已取消。")
        sys.exit(130)
    except (
        OSError,
        RuntimeError,
        ValueError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        say(f"运行失败  {exc}")
        sys.exit(1)
