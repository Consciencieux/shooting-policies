"""Interactive choices for training, evaluating, and benchmarking a driver."""
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from tankdriver.experiment import PRESETS, default_workers, set_budget
from tankdriver.paths import MODELS, RUNS
from tankdriver.progress import enable_vt, text_width


TEST_OPTIONS = {
    "players": ("2", "3", "4"),
    "pairs": ("16", "32", "48", "64"),
}
WORKER_OPTIONS = ("2", "4", "6", "8")
LABELS = {
    "task": "要做什么",
    "preset": "训练档位",
    "init": "起点权重",
    "archive": "对照基线",
    "model": "测试模型",
    "baseline": "对照冠军",
    "players": "测试几台车",
    "pairs": "测试地图数",
    "workers": "并发进程",
}
VALUE_LABELS = {
    "train": "训练模型",
    "eval": "快速测试现有模型",
    "benchmark": "正式复测对标",
    "quick": "冒烟",
    "standard": "接力训练",
    "scratch": "从零重训",
}
UNITS = {"players": "台", "pairs": "张", "workers": "个"}
HINTS = {
    "task": "快速测试对阵游戏电脑；正式复测按固定考卷对标历史版本并判定晋升。",
    "preset": "冒烟检查训练链路；接力训练从现有权重继续；从零重训重新模仿并强化。",
    "init": "接力训练的初始 .pt 权重文件。",
    "archive": "训练期间保留在历史池并对标门禁的基线模型（可选）。",
    "model": "待测试或待复测的 ONNX 车手模型。",
    "baseline": "正式复测对比的上一代冠军 ONNX（可选，不选则只跑固定考卷）。",
    "players": "每场上阵的车手总数，包含待评估的车手。",
    "pairs": "关道具和开道具各用这些地图，每个种子打两场。两车测试会交换出生位。",
    "workers": "并行运行的 Godot 采样进程数，通常设为物理核心数左右最快。",
}


def available_models():
    found = []
    seen = set()
    sources = (
        (RUNS.glob("*/candidate/driver.onnx"), "候选"),
        (MODELS.glob("*/driver.onnx"), "已验收"),
    )
    for paths, label in sources:
        for path in paths:
            resolved = path.resolve()
            if resolved in seen or not path.is_file():
                continue
            seen.add(resolved)
            folder = path.parent.parent.name if label == "候选" else path.parent.name
            found.append((resolved, f"{label} ({folder})"))
    return sorted(found, key=lambda row: row[0].stat().st_mtime, reverse=True)


def available_checkpoints():
    found = []
    seen = set()
    sources = (
        (MODELS.glob("*/driver.pt"), lambda p: f"已验收 ({p.parent.name})"),
        (RUNS.glob("*/candidate/driver.pt"), lambda p: f"候选 ({p.parent.parent.name})"),
        (RUNS.glob("*/candidate/work/iter-*/driver.pt"), lambda p: f"轮次 ({p.parents[2].name}/{p.parent.name})"),
        (RUNS.glob("*/candidate/work/warm.pt"), lambda p: f"热身 ({p.parents[2].name})"),
    )
    for paths, describe in sources:
        for path in paths:
            resolved = path.resolve()
            if resolved in seen or not path.is_file():
                continue
            seen.add(resolved)
            found.append((resolved, describe(path)))
    return sorted(found, key=lambda row: row[0].stat().st_mtime, reverse=True)


def model_ready(run=None):
    return bool(available_models())


def eval_driver(run):
    candidate = Path(run) / "candidate" / "driver.onnx"
    if candidate.is_file():
        return candidate.resolve()
    models = available_models()
    if models:
        return models[0][0]
    return candidate


def choices(key, *, has_model, current=None):
    if key == "task":
        values = ["train"]
        if has_model:
            values.extend(["eval", "benchmark"])
        return values
    if key == "preset":
        return ["quick", "standard", "scratch"] if available_checkpoints() else ["quick", "scratch"]
    if key == "init":
        return [str(path) for path, _label in available_checkpoints()]
    if key == "model":
        return [str(path) for path, _label in available_models()]
    if key in ("archive", "baseline"):
        return ["", *(str(path) for path, _label in available_models())]
    if key == "workers":
        values = list(WORKER_OPTIONS)
        default_text = str(default_workers())
        if default_text not in values:
            values.append(default_text)
        if current is not None and str(current) not in values:
            values.append(str(current))
        values.sort(key=int)
        return values
    values = list(TEST_OPTIONS[key])
    if current is not None and str(current) not in values:
        values.append(str(current))
        values.sort(key=int)
    return values


def options(key, selected, *, has_model):
    values = choices(key, has_model=has_model, current=selected.get(key))
    if key == "task":
        return [(value, VALUE_LABELS[value]) for value in values]
    if key == "preset":
        return [
            (value, f"{VALUE_LABELS[value]}（{PRESETS[value].rounds} 轮／每组 {PRESETS[value].matches} 场）")
            for value in values
        ]
    if key == "init":
        labels = {str(path): label for path, label in available_checkpoints()}
        return [(value, labels[value]) for value in values]
    if key in ("model", "archive", "baseline"):
        labels = {str(path): label for path, label in available_models()}
        return [(value, "无" if value == "" else labels[value]) for value in values]
    return [(value, f"{value} {UNITS[key]}") for value in values]


def rows_for(selected, *, has_model):
    if selected["task"] == "train":
        order = ["task", "preset"]
        if selected["preset"] == "standard":
            order.append("init")
        order.extend(["archive", "workers"])
    elif selected["task"] == "eval":
        order = ["task", "model", "players", "pairs", "workers"]
    else:
        order = ["task", "model", "baseline", "workers"]
    return [
        key for key in order
        if len(choices(key, has_model=has_model, current=selected.get(key))) > 1
    ]


def keep_valid(selected, *, has_model):
    for key in ("task", "preset", "workers"):
        values = choices(key, has_model=has_model, current=selected.get(key))
        if selected.get(key) not in values:
            selected[key] = values[0]
    for key in TEST_OPTIONS:
        values = choices(key, has_model=has_model, current=selected.get(key))
        if selected.get(key) not in values:
            selected[key] = values[0]
    checkpoints = choices("init", has_model=has_model)
    if selected.get("init") not in checkpoints:
        selected["init"] = checkpoints[0] if checkpoints else ""
    if has_model:
        models = choices("model", has_model=True)
        if selected.get("model") not in models:
            selected["model"] = models[0]
    else:
        selected["model"] = ""
    for key in ("archive", "baseline"):
        values = choices(key, has_model=has_model)
        if selected.get(key) not in values:
            selected[key] = ""
    return selected


def selection_from(args, *, has_model):
    models = available_models()
    checkpoints = available_checkpoints()
    accepted = [str(path) for path, label in models if label.startswith("已验收")]
    default_archive = str(args.archive.resolve()) if getattr(args, "archive", None) else (accepted[0] if accepted else "")
    default_baseline = str(args.baseline.resolve()) if getattr(args, "baseline", None) else (accepted[0] if accepted else "")
    if getattr(args, "benchmark", None):
        task = "benchmark"
    elif getattr(args, "eval_only", None):
        task = "eval"
    else:
        task = "train"
    selected = {
        "task": task,
        "preset": args.preset if args.preset in PRESETS else "scratch",
        "init": str(args.init.resolve()) if getattr(args, "init", None) else (str(checkpoints[0][0]) if checkpoints else ""),
        "archive": default_archive,
        "model": str(eval_driver(args.run)) if has_model else "",
        "baseline": default_baseline,
        "players": str(args.players),
        "pairs": str(args.pairs),
        "workers": str(args.workers),
    }
    return keep_valid(selected, has_model=has_model)


def apply(args, selected):
    args.workers = int(selected["workers"])
    args.eval_only = None
    args.benchmark = None
    args.baseline = None
    if selected["task"] == "eval":
        args.eval_only = Path(selected["model"])
        args.players = int(selected["players"])
        args.pairs = int(selected["pairs"])
        return args
    if selected["task"] == "benchmark":
        args.benchmark = Path(selected["model"])
        args.baseline = Path(selected["baseline"]) if selected.get("baseline") else None
        return args
    args.preset = selected["preset"]
    args.init = Path(selected["init"]) if args.preset == "standard" and selected.get("init") else None
    args.archive = Path(selected["archive"]) if selected.get("archive") else None
    args.matches = args.iterations = None
    set_budget(args, "iterations")
    return args


def latest_resume(run, iterations):
    if not Path(run).is_dir():
        return None
    found = []
    for path in Path(run).glob("candidate/work/iter-*/resume.pt"):
        number = path.parent.name.removeprefix("iter-")
        if number.isdigit():
            found.append((int(number), path))
    if not found:
        return None
    iteration, path = max(found)
    if iterations is not None and iteration >= iterations:
        return None
    return path


def frame(selected, rows, cursor, run, has_model):
    lines = ["", "  Tank Trouble 坦克 AI", f"  输出目录  {run}"]
    if selected["task"] in ("eval", "benchmark") and "model" not in rows:
        selected_model = selected.get("model") or str(eval_driver(run))
        label = next((label for path, label in available_models() if str(path) == selected_model), selected_model)
        lines.append(f"  目标模型  {label}")
    elif selected["task"] == "train" and selected["preset"] == "standard" and "init" not in rows and selected.get("init"):
        label = next((label for path, label in available_checkpoints() if str(path) == selected["init"]), selected["init"])
        lines.append(f"  起点权重  {label}")
    if selected["task"] == "train" and has_model:
        lines.append("  提示：在同一输出目录从零重训会覆盖该目录的候选与过程数据。")
    lines.append("")
    label_width = max((text_width(LABELS[key]) for key in rows), default=0)
    for index, key in enumerate(rows):
        mark = f"{index + 1}." if cursor is None else "› " if cursor == index else "  "
        shown = []
        for number, (value, label) in enumerate(options(key, selected, has_model=has_model), 1):
            if value == selected[key]:
                label = f"[{label}]"
            shown.append(f"{number}) {label}" if cursor is None else label)
        label = LABELS[key]
        padding = " " * (label_width - text_width(label))
        lines.append(f"  {mark} {label}{padding}  {'  '.join(shown)}")
        if cursor is None or cursor == index:
            lines.append(f"      {HINTS[key]}")
    lines.append("")
    if cursor is not None:
        lines.append("  ↑↓ 切换设置项    ←→ 调整选项    Enter 开始    Esc/q 退出")
    lines.append("")
    return "\n".join(lines)


def resume_text(run, pending, iterations):
    done = int(pending.parent.name.removeprefix("iter-"))
    total = f"设定共 {iterations} 轮" if iterations is not None else "可继续训练"
    return "\n".join([
        "",
        "  这个目录还有未完成的训练",
        f"  目录  {run}",
        f"  进度  第 {done} 轮已保存，{total}",
        "  重新开始会覆盖这个目录里的热身模型和已保存轮次。",
        "",
    ])


def cycle(selected, key, step, *, has_model):
    values = [value for value, _label in options(key, selected, has_model=has_model)]
    index = values.index(selected[key])
    selected[key] = values[(index + step) % len(values)]
    keep_valid(selected, has_model=has_model)


def _interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def read_key(fd):
    """Read one key from a raw file descriptor.

    Arrow keys arrive as an Esc byte followed by the rest of the sequence.
    Reading through sys.stdin would buffer those following bytes, so a later
    select on the descriptor would time out and the key would look like Esc.
    """
    import select

    while True:
        char = os.read(fd, 1)
        if char == b"\x03":
            raise KeyboardInterrupt
        if not char:
            return "esc"
        if char == b"\x1b":
            if not select.select([fd], [], [], 0.05)[0]:
                return "esc"
            if os.read(fd, 1) not in (b"[", b"O"):
                continue
            sequence = bytearray()
            while select.select([fd], [], [], 0.05)[0]:
                byte = os.read(fd, 1)
                if not byte:
                    break
                sequence.extend(byte)
                if b"@" <= byte <= b"~":
                    break
            arrow = {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}.get(bytes(sequence))
            if arrow:
                return arrow
            continue
        if char in (b"\r", b"\n"):
            return "enter"
        text = char.decode("ascii", errors="ignore").lower()
        if text.isalpha():
            return text


@contextmanager
def key_reader():
    if sys.platform == "win32":
        import msvcrt

        def read():
            while True:
                key = msvcrt.getwch()
                if key in ("\x00", "\xe0"):
                    code = msvcrt.getwch()
                    arrow = {"H": "up", "P": "down", "K": "left", "M": "right"}.get(code)
                    if arrow:
                        return arrow
                    continue
                if key in ("\r", "\n"):
                    return "enter"
                if key == "\x1b":
                    return "esc"
                if key == "\x03":
                    raise KeyboardInterrupt
                if key.isalpha():
                    return key.lower()

        yield read
        return

    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield lambda: read_key(fd)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def plain_panel(selected, *, run, has_model):
    while True:
        rows = rows_for(selected, has_model=has_model)
        print(frame(selected, rows, None, run, has_model), end="")
        print("输入「行号 选项号」修改，直接回车开始，q 取消。")
        try:
            answer = input("> ").strip().lower()
        except EOFError:
            return None
        if answer == "":
            return selected
        if answer in ("q", "esc"):
            return None
        parts = answer.split()
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            print("请输入行号和选项号，例如 1 2。")
            continue
        row_number, option_number = (int(part) for part in parts)
        if not 1 <= row_number <= len(rows):
            print("没有这一行。")
            continue
        values = options(rows[row_number - 1], selected, has_model=has_model)
        if not 1 <= option_number <= len(values):
            print("没有这个选项。")
            continue
        selected[rows[row_number - 1]] = values[option_number - 1][0]
        keep_valid(selected, has_model=has_model)


def run_panel(selected, *, run, has_model):
    if not _interactive():
        return plain_panel(selected, run=run, has_model=has_model)
    if not rows_for(selected, has_model=has_model):
        return selected
    enable_vt()
    cursor = 0
    sys.stdout.write("\033[?1049h\033[?25l")
    sys.stdout.flush()
    try:
        with key_reader() as read:
            while True:
                rows = rows_for(selected, has_model=has_model)
                if not rows:
                    return selected
                cursor %= len(rows)
                sys.stdout.write("\033[H\033[J")
                sys.stdout.write(frame(selected, rows, cursor, run, has_model))
                sys.stdout.flush()
                key = read()
                if key == "up":
                    cursor -= 1
                elif key == "down":
                    cursor += 1
                elif key == "left":
                    cycle(selected, rows[cursor], -1, has_model=has_model)
                elif key == "right":
                    cycle(selected, rows[cursor], 1, has_model=has_model)
                elif key == "enter":
                    return selected
                elif key in ("esc", "q"):
                    return None
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")
        sys.stdout.flush()


def ask_resume(run, pending, iterations):
    print(resume_text(run, pending, iterations), end="")
    if not _interactive():
        print("1 接着训练")
        print("2 重新开始")
        print("q 取消")
        while True:
            try:
                answer = input("> ").strip().lower()
            except EOFError:
                return "cancel"
            if answer in ("", "1", "y", "yes"):
                return "resume"
            if answer in ("2", "n"):
                return "new"
            if answer in ("q", "esc"):
                return "cancel"
            print("请输入 1、2 或 q。")
    enable_vt()
    print("  [Enter] 接着训练    [N] 重新开始    [Esc] 取消")
    with key_reader() as read:
        while True:
            key = read()
            if key == "enter":
                return "resume"
            if key == "n":
                return "new"
            if key in ("esc", "q"):
                return "cancel"


def choose(args, *, ask=ask_resume, panel=run_panel, settings=True):
    if args.resume or args.eval_only or args.benchmark or args.init or args.demo:
        return args
    has_model = model_ready(args.run)
    metadata = Path(args.run) / "metadata.json"
    iterations = args.iterations
    if settings and metadata.is_file():
        iterations = json.loads(metadata.read_text(encoding="utf-8"))["arguments"].get("iterations", iterations)
    pending = latest_resume(args.run, iterations)
    if pending is not None:
        decision = ask(args.run, pending, iterations)
        if decision == "cancel":
            return None
        if decision == "resume":
            args.resume = pending
            return args
    if not settings:
        return args
    selected = selection_from(args, has_model=has_model)
    result = panel(selected, run=args.run, has_model=has_model)
    if result is None:
        return None
    return apply(args, result)
