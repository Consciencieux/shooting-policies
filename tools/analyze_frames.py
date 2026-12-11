"""Frame-level audit of recorded decisions (board699.actions18).

Reads the binary records written by godot/MatchRollouts.cs and reports, per situation,
how often the executed action reverses, stands still, drives forward or fires.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tankdriver.policy import RECORD

TANK_RADIUS = 22.0
SHOT_RADIUS = 4.0
MARGIN = 4.0
CLEARANCE = TANK_RADIUS + SHOT_RADIUS + MARGIN
CELL = 96.0 * 12.0
SHOT_SPEED = 330.0
HORIZON = 0.85
REACH = SHOT_SPEED * HORIZON

SITUATIONS = (
    ("直线来弹", "board[30] > 0.5"),
    ("近距非直线/反弹", "board[30] == 0 且 280px 内有逼近光路"),
    ("自己的弹在近处", "己方炮弹距本体 < 280px"),
    ("敌人可见", "board[13] > 0.5"),
)


def load(paths):
    paths = [Path(path) for path in paths]
    if not paths:
        raise SystemExit("没有匹配的记录文件")
    return np.concatenate([np.fromfile(path, dtype=RECORD) for path in paths])


def situations(board):
    shells = board[:, 70:190].reshape(-1, 20, 6)
    position = shells[:, :, :2] * CELL
    direction = shells[:, :, 2:4]
    length = np.linalg.norm(direction, axis=-1, keepdims=True).clip(min=1e-6)
    direction = direction / length
    active = shells[:, :, 5] > 0.5
    distance = np.linalg.norm(position, axis=-1)
    # Distance from the hull to the shell's straight line, and whether it is closing in.
    cross = direction[:, :, 0] * position[:, :, 1] - direction[:, :, 1] * position[:, :, 0]
    closing = (direction * position).sum(-1) < 0
    near_threat = (active & closing & (distance < REACH) & (np.abs(cross) < CLEARANCE)).any(1)
    own_near = (active & (shells[:, :, 4] > 0.5) & (distance < REACH)).any(1)
    direct = board[:, 30] > 0.5
    return {
        "直线来弹": direct,
        "近距非直线/反弹": near_threat & ~direct,
        "自己的弹在近处": own_near,
        "敌人可见": board[:, 13] > 0.5,
    }


def episodes(records):
    ends = np.flatnonzero(records["end"] == 1)
    if not len(ends):
        return np.zeros(0)
    starts = np.concatenate(([0], ends[:-1] + 1))
    return ends - starts + 1


def report(name, records, draws=None, matches=None):
    board = records["board"]
    action = records["action"].astype(np.int64)
    throttle = action // 6 - 1
    turn = action // 2 % 3 - 1
    fire = action % 2
    masks = situations(board)
    print(f"\n=== {name}  帧数 {len(board)} ===")
    print("| 局面 | 帧数 | 油门=+1 | 油门=0 | 油门=-1 | 转向≠0 | 开火 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for label, _ in SITUATIONS:
        mask = masks[label]
        total = int(mask.sum())
        if not total:
            print(f"| {label} | 0 | - | - | - | - | - |")
            continue
        rates = [
            float((throttle[mask] == 1).mean()),
            float((throttle[mask] == 0).mean()),
            float((throttle[mask] == -1).mean()),
            float((turn[mask] != 0).mean()),
            float(fire[mask].mean()),
        ]
        print(f"| {label} | {total} | " + " | ".join(f"{rate:.1%}" for rate in rates) + " |")
    lengths = episodes(records)
    if len(lengths):
        print(
            f"回合步数 最小 {lengths.min()} / 中位 {int(np.median(lengths))} / "
            f"最大 {lengths.max()}，回合数 {len(lengths)}，"
            f"超时平局 {draws if draws is not None else '-'}/{matches if matches else len(lengths)}"
        )


def rows_summary(folder):
    total = {"matches": 0, "wins": 0, "losses": 0, "draws": 0}
    for path in sorted(Path(folder).glob("*.json")):
        for row in json.loads(path.read_text(encoding="utf-8")):
            total["matches"] += 1
            total["wins"] += row["result"] == 1
            total["losses"] += row["result"] == -1
            total["draws"] += row["result"] == 0
    return total


def main():
    parser = argparse.ArgumentParser(description="按局面统计记录帧的油门/转向/开火分布")
    parser.add_argument("folder", nargs="+", help="包含 .bin 记录的目录")
    parser.add_argument("--rows", help="同时汇总该目录下的 .json 对局结果")
    args = parser.parse_args()
    paths = []
    for folder in args.folder:
        paths.extend(sorted(Path(folder).glob("*.bin")))
    records = load(paths)
    summary = rows_summary(args.rows) if args.rows else None
    print(f"合计 {len(records)} 帧，来自 {len(paths)} 个记录文件")
    report("全部", records, summary["draws"] if summary else None, summary["matches"] if summary else None)
    if summary:
        print(
            f"对局 {summary['matches']} 场，胜 {summary['wins']}，"
            f"负 {summary['losses']}，平 {summary['draws']}"
        )


if __name__ == "__main__":
    main()
