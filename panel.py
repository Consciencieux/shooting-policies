"""Start panel for train.py.

Arrow keys change the current row when both streams are terminals. A pipe falls
back to numbered input. The rows are this project's real choices: whether to
train or score the published driver, how many matches each of the four rollout groups
plays, how many PPO rounds to run, and how many computers the held-out
evaluation uses.
"""
import os
import sys
from contextlib import contextmanager
from pathlib import Path


PRESETS = {
    "players": ("2", "3", "4"),
    "matches": ("32", "64", "128"),
    "iterations": ("1", "5", "10"),
}
LABELS = {
    "task": "任务",
    "players": "评估人数",
    "matches": "每组场数",
    "iterations": "训练轮数",
}
VALUE_LABELS = {
    "train": "训练",
    "eval": "只评估",
    "2": "2 台",
    "3": "3 台",
    "4": "4 台",
    "32": "32 场",
    "64": "64 场",
    "128": "128 场",
    "1": "1 轮",
    "5": "5 轮",
    "10": "10 轮",
}
HINTS = {
    "task": "训练先采集示范，做模仿和纠偏，再按轮次采样、更新和选模。只评估读取已发布的 driver.onnx，不再更新权重。",
    "players": "这一项只改变最后留出评估和只评估时的电脑数量。训练时的四组对局仍按脚本安排，不随人数改变。",
    "matches": "示范、纠偏和每一轮 PPO 都按这个场数采样，并分成四组运行。",
    "iterations": "PPO 做几轮。每轮结束写入 resume.pt，下次可以从已保存的轮次接着训。",
}


def choices(key, *, has_model, current=None):
    if key == "task":
        values = ["train"]
        if has_model:
            values.append("eval")
        return values
    values = list(PRESETS[key])
    if current is not None and str(current) not in values:
        values.append(str(current))
        values.sort(key=int)
    return values


def options(key, selected, *, has_model):
    values = choices(key, has_model=has_model, current=selected.get(key))
    return [(value, VALUE_LABELS.get(value, value)) for value in values]


def rows_for(selected, *, has_model):
    order = ["task"]
    if selected["task"] == "train":
        order += ["matches", "iterations"]
    order.append("players")
    return [
        key for key in order
        if len(choices(key, has_model=has_model, current=selected.get(key))) > 1
    ]


def keep_valid(selected, *, has_model):
    allowed = choices("task", has_model=has_model)
    if selected["task"] not in allowed:
        selected["task"] = allowed[0]
    for key in ("players", "matches", "iterations"):
        values = choices(key, has_model=has_model, current=selected[key])
        if selected[key] not in values:
            selected[key] = values[0]
    return selected


def selection_from(args, *, has_model):
    selected = {
        "task": "train",
        "players": str(args.players),
        "matches": str(args.matches),
        "iterations": str(args.iterations),
    }
    return keep_valid(selected, has_model=has_model)


def published_driver(run):
    run = Path(run)
    root = Path(__file__).resolve().parent / "models"
    pointer = run / "published"
    if pointer.is_file():
        name = pointer.read_text(encoding="utf-8").strip()
        if name:
            return root / name / "driver.onnx"
    return root / run.name / "driver.onnx"


def model_ready(run):
    run = Path(run)
    return published_driver(run).is_file() or (run / "warm.onnx").is_file()


def eval_driver(run):
    published = published_driver(run)
    if published.is_file():
        return published
    return Path(run) / "warm.onnx"


def apply(args, selected):
    args.players = int(selected["players"])
    if selected["task"] == "eval":
        args.eval_only = eval_driver(args.run)
        return args
    args.matches = int(selected["matches"])
    args.iterations = int(selected["iterations"])
    return args


def latest_resume(run, iterations):
    if not Path(run).is_dir():
        return None
    found = []
    for path in Path(run).glob("iter-*/resume.pt"):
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
    lines = ["", "  Tank Trouble 车手训练", f"  输出目录  {run}"]
    if selected["task"] == "eval":
        lines.append(f"  评估文件  {eval_driver(run)}")
    elif has_model:
        lines.append("  重新训练会覆盖这个目录里的热身模型和已保存轮次。已发布的车手按完成时间另存。")
    lines.append("")
    for index, key in enumerate(rows):
        mark = ">" if cursor == index else " "
        shown = "  ".join(
            f"[{label}]" if value == selected[key] else label
            for value, label in options(key, selected, has_model=has_model)
        )
        lines.append(f"  {mark} {LABELS[key]}  {shown}")
        if cursor is None or cursor == index:
            lines.append(f"      {HINTS[key]}")
    lines.append("")
    if cursor is not None:
        lines.append("  ↑↓ 换行    ←→ 换选项    Enter 开始    Esc 取消")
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
    pending = latest_resume(args.run, args.iterations)
    if pending is not None:
        decision = ask(args.run, pending, args.iterations)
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
