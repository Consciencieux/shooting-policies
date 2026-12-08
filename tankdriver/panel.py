"""Interactive choices for training and testing an existing driver."""
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

from tankdriver.experiment import PRESETS, set_budget
from tankdriver.paths import MODELS, RUNS
from tankdriver.progress import text_width


TEST_OPTIONS = {
    "players": ("2", "3", "4"),
    "pairs": ("16", "32", "48", "64"),
}
LABELS = {
    "task": "要做什么",
    "preset": "训练档位",
    "players": "测试几台车",
    "pairs": "测试地图数",
}
VALUE_LABELS = {
    "train": "训练模型",
    "eval": "快速测试现有模型",
    "quick": "冒烟",
    "standard": "接力训练",
    "scratch": "从零重训",
}
UNITS = {"players": "台", "pairs": "张"}
HINTS = {
    "task": "快速测试对阵游戏电脑。正式复测通过命令行的 --benchmark 运行。",
    "preset": "冒烟检查训练链路。从现有权重接力可用 --preset standard --init。",
    "players": "每场上阵的车手总数，包含待评估的车手。",
    "pairs": "关道具和开道具各用这些地图，每个种子打两场。两车测试会交换出生位。",
}


def choices(key, *, has_model, current=None):
    if key == "task":
        values = ["train"]
        if has_model:
            values.append("eval")
        return values
    if key == "preset":
        return ["quick", "standard", "scratch"]
    if key == "model":
        return [str(path) for path, _label in available_models()]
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
        return [(value, f"{VALUE_LABELS[value]}（{PRESETS[value].rounds} 轮／每组 {PRESETS[value].matches} 场）")
                for value in values]
    if key == "model":
        labels = {str(path): label for path, label in available_models()}
        return [(value, labels[value]) for value in values]
    return [(value, f"{value} {UNITS[key]}") for value in values]


def rows_for(selected, *, has_model):
    order = ["task", "preset"] if selected["task"] == "train" else ["task", "model", "players", "pairs"]
    return [
        key for key in order
        if len(choices(key, has_model=has_model, current=selected.get(key))) > 1
    ]


def keep_valid(selected, *, has_model):
    allowed = choices("task", has_model=has_model)
    if selected["task"] not in allowed:
        selected["task"] = allowed[0]
    for key in TEST_OPTIONS:
        values = choices(key, has_model=has_model, current=selected[key])
        if selected[key] not in values:
            selected[key] = values[0]
    if has_model:
        models = choices("model", has_model=True)
        if selected.get("model") not in models:
            selected["model"] = models[0]
    return selected


def selection_from(args, *, has_model):
    selected = {
        "task": "train",
        "players": str(args.players),
        "preset": args.preset if args.preset in PRESETS else "scratch",
        "pairs": str(args.pairs),
        "model": str(eval_driver(args.run)) if model_ready(args.run) else "",
    }
    return keep_valid(selected, has_model=has_model)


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
            found.append((resolved, f"{label} · {folder}"))
    return sorted(found, key=lambda row: row[0].stat().st_mtime, reverse=True)


def model_ready(run):
    return bool(available_models())


def eval_driver(run):
    candidate = Path(run) / "candidate" / "driver.onnx"
    if candidate.is_file():
        return candidate
    models = available_models()
    if models:
        return models[0][0]
    return Path(run) / "candidate" / "driver.onnx"


def apply(args, selected):
    args.players = int(selected["players"])
    args.pairs = int(selected["pairs"])
    if selected["task"] == "eval":
        args.eval_only = Path(selected["model"])
        return args
    args.preset = selected["preset"]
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
    if iteration >= iterations:
        return None
    return path


def frame(selected, rows, cursor, run, has_model):
    lines = ["", "  Tank Trouble 坦克 AI 训练", f"  输出目录  {run}"]
    if selected["task"] == "eval":
        selected_model = selected.get("model") or str(eval_driver(run))
        label = next((label for path, label in available_models() if str(path) == selected_model), selected_model)
        lines.append(f"  测试模型  {label}")
    elif has_model:
        lines.append("  重新训练会覆盖本目录的候选与过程数据。")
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
    return "\n".join([
        "",
        "  这个目录还有未完成的训练",
        f"  目录  {run}",
        f"  进度  第 {done} 轮已保存，设定共 {iterations} 轮",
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


def _enable_vt():
    if sys.platform != "win32":
        return
    import ctypes
    handle = ctypes.windll.kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint()
    if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 0x0004)


def read_key(fd):
    """Read one key from a raw file descriptor.

    Arrow keys arrive as an Esc byte followed by the rest of the sequence.
    Reading through sys.stdin would buffer those following bytes, so a later
    select on the descriptor would time out and the key would look like Esc.
    """
    import select

    while True:
        try:
            char = os.read(fd, 1)
        except KeyboardInterrupt:
            raise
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
    _enable_vt()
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
    if args.resume or args.eval_only or args.init or args.demo:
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
