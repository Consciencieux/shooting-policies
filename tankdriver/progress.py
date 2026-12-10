"""Terminal progress for the training stages in this repository.

Godot writes ``Output.progress`` after each match. This module polls that file
and draws the surrounding stages: game preparation, the four rollout groups,
imitation, the policy update, and evaluation.
"""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


DIFFICULTY = ("简单", "普通", "困难")


def enable_vt():
    if sys.platform != "win32":
        return
    try:
        import ctypes
        handle = ctypes.windll.kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint()
        if ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def configure_terminal():
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    enable_vt()


def format_duration(seconds):
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def rollout_detail(mode, index, *, against_history):
    items = "有道具" if index % 4 else "无道具"
    seats = "2–4 人" if index % 4 == 3 else "2 人"
    level = index % 3 if mode == "demo" else (2, 0, 2, 1)[index % 4]
    rival = "，对历史模型" if against_history and index % 4 == 3 else ""
    return f"{items}，{seats}，{DIFFICULTY[level]}{rival}"


def parse_progress(text):
    done, sep, total = text.strip().partition("/")
    if sep and done.isdigit() and total.isdigit():
        return int(done), int(total)
    return None


def bar(current, total, width=16):
    if total <= 0:
        return "─" * width
    filled = max(0, min(width, round(width * current / total)))
    return "━" * filled + "─" * (width - filled)


def text_width(text):
    width = 0
    for char in text:
        code = ord(char)
        if 0x2500 <= code <= 0x257F:
            width += 1
        elif (
            0x1100 <= code <= 0x115F
            or 0x2E80 <= code <= 0xA4CF
            or 0xAC00 <= code <= 0xD7A3
            or 0xF900 <= code <= 0xFAFF
            or 0xFE10 <= code <= 0xFE19
            or 0xFE30 <= code <= 0xFE6F
            or 0xFF00 <= code <= 0xFF60
            or 0xFFE0 <= code <= 0xFFE6
        ):
            width += 2
        else:
            width += 1
    return width


def fit_width(text, width):
    if width <= 0:
        return ""
    if text_width(text) <= width:
        return text
    prefix = []
    used = text_width("…")
    for char in text:
        used += text_width(char)
        if used > width:
            break
        prefix.append(char)
    return "".join(prefix) + "…"


class Tally:
    """Add one rollout job's match count onto a shared evaluation row."""

    def __init__(self, board, key, detail):
        self.board = board
        self.key = key
        self.detail = detail
        self.seen = 0

    def __call__(self, done, total, note=None):
        self.board.adjust(self.key, done - self.seen, note or self.detail)
        self.seen = done


class Progress:
    def __init__(self, stream=None, *, tty=None, interval=0.4, width=None, quiet=False):
        self.stream = stream or sys.stdout
        self.quiet = bool(quiet)
        is_tty = self.stream.isatty() if tty is None else bool(tty)
        self.tty = is_tty and not self.quiet
        self.color = self.tty and not os.environ.get("NO_COLOR")
        self.interval = interval
        self.width = width
        self._lock = threading.Lock()
        self._rows = {}
        self._order = []
        self._title = ""
        self._drawn = 0
        self._milestone = {}
        self._announced = False
        self._frame_next = 0.0
        self._stage_started = 0.0
        if self.tty:
            enable_vt()

    def open(self, title, rows):
        with self._lock:
            self._close()
            self._title = title
            self._announced = False
            self._milestone = {}
            self._order = []
            self._rows = {}
            self._stage_started = time.monotonic()
            for key, label, detail, total in rows:
                self._order.append(key)
                self._rows[key] = {"label": label, "detail": detail, "current": 0, "total": total}
            self._paint(force=True)

    def set(self, key, current, detail=None):
        with self._lock:
            row = self._rows[key]
            row["current"] = max(0, min(row["total"], current)) if row["total"] else current
            if detail is not None:
                row["detail"] = detail
            done = row["total"] and row["current"] >= row["total"]
            self._paint(force=done)

    def adjust(self, key, delta, detail=None):
        with self._lock:
            row = self._rows[key]
            row["current"] = max(0, min(row["total"], row["current"] + delta))
            if detail is not None:
                row["detail"] = detail
            done = row["total"] and row["current"] >= row["total"]
            self._paint(force=done or delta < 0)

    def current(self, key):
        with self._lock:
            return self._rows[key]["current"]

    def close(self):
        with self._lock:
            self._close()

    def log(self, message):
        with self._lock:
            if self.tty and self._drawn:
                self.stream.write(f"\033[{self._drawn}F\033[J")
                self._drawn = 0
            self.stream.write(f"  {message}\n")
            self.stream.flush()
            if self.tty and self._order:
                self._paint(force=True)

    def _close(self):
        if not self._order:
            return
        self._paint(force=True)
        if self.tty:
            self._drawn = 0
        self._order = []
        self._rows = {}
        self._title = ""

    def _paint(self, force=False):
        if self.quiet:
            return
        now = time.monotonic()
        if self.tty:
            if not force and now < self._frame_next:
                return
            self._frame_next = now + self.interval
            if self._drawn:
                self.stream.write(f"\033[{self._drawn}F")
            self.stream.write("\033[J")
            text = self._render(now)
            self.stream.write(text)
            self.stream.flush()
            self._drawn = text.count("\n")
            return
        if self._title and not self._announced:
            self.stream.write(f"  {self._title}\n")
            self._announced = True
        for key in self._order:
            row = self._rows[key]
            total = row["total"]
            current = row["current"]
            done = total > 0 and current >= total
            if total > 0:
                quarter = 4 if done else (current * 4) // total
                if quarter <= 0 and not done:
                    continue
            else:
                quarter = current
            if quarter <= self._milestone.get(key, 0):
                continue
            self._milestone[key] = quarter
            self.stream.write(f"  {self._title}  {current}/{total}  {row['label']}  {row['detail']}\n")
        self.stream.flush()

    def _render(self, now):
        size = shutil.get_terminal_size((80, 24))
        width = max(1, (self.width or size.columns) - 1)
        total_done = sum(row["current"] for row in self._rows.values())
        total_all = sum(row["total"] for row in self._rows.values())
        elapsed = format_duration(now - self._stage_started)
        if total_all > 0:
            pct = f"{100 * total_done // total_all}%"
            header = f"  {self._title}  {total_done}/{total_all} ({pct})  已用 {elapsed}"
        else:
            header = f"  {self._title}  已用 {elapsed}"
        header_line = fit_width(header, width)
        if self.color:
            header_line = f"\033[1m{header_line}\033[0m"
        lines = [header_line]
        keys = sorted(self._order, key=lambda key: (
            self._rows[key]["current"] >= self._rows[key]["total"],
            self._rows[key]["current"] == 0,
        ))[:max(0, size.lines - 2)]
        for key in keys:
            row = self._rows[key]
            count = f"{row['current']}/{row['total']}"
            body = f"  {count:>7}  {row['label']}  {row['detail']}"
            graphic = "  " + bar(row["current"], row["total"])
            line = body + graphic if text_width(body + graphic) <= width else fit_width(body, width)
            lines.append(line)
        return "\n".join(lines) + "\n"


def _read_progress(path, seen, on_progress):
    if path is None or on_progress is None or not path.is_file():
        return seen
    try:
        parsed = parse_progress(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return seen
    if parsed and parsed[0] != seen:
        on_progress(*parsed)
        return parsed[0]
    return seen


def run_process(command, log_path, timeout, *, cwd=None, progress_path=None, on_progress=None, append=False):
    """Run a process, copy its output to a log, and poll a match-count file."""
    progress_path = Path(progress_path) if progress_path else None
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if progress_path:
        progress_path.unlink(missing_ok=True)
        Path(str(progress_path) + ".tmp").unlink(missing_ok=True)
    seen = None
    with log_path.open("a" if append else "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        output = proc.stdout
        if output is None:
            raise RuntimeError(f"Process has no stdout pipe: {command}")

        def drain():
            try:
                for line in output:
                    log.write(line)
                log.flush()
            except (OSError, ValueError):
                pass

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        deadline = time.monotonic() + timeout
        try:
            while True:
                seen = _read_progress(progress_path, seen, on_progress)
                if proc.poll() is not None:
                    seen = _read_progress(progress_path, seen, on_progress)
                    break
                if time.monotonic() > deadline:
                    proc.kill()
                    proc.wait()
                    raise subprocess.TimeoutExpired(command, timeout)
                time.sleep(0.2)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            reader.join(timeout=2)
            output.close()
            reader.join(timeout=1)
            if progress_path:
                progress_path.unlink(missing_ok=True)
                Path(str(progress_path) + ".tmp").unlink(missing_ok=True)
    code = proc.returncode
    if isinstance(code, int) and code != 0:
        raise subprocess.CalledProcessError(code, command)
    return seen
