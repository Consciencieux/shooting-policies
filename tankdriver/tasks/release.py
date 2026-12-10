"""Check a model against release gates and prepare a GitHub Release package."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

from tankdriver.experiment import TEST_PAIRS, file_reference, release_budget_met, write_json
from tankdriver.paths import ROOT
from tankdriver.progress import configure_terminal
from tankdriver.tasks.benchmark import (
    DODGE, FIXED_OPPONENTS, benchmark_conditions, committed, matches, qualify,
)

def repository_from_origin(override=None):
    if override:
        return override
    origin = subprocess.check_output(
        ["git", "remote", "get-url", "origin"], cwd=ROOT, text=True,
    ).strip()
    if "://" in origin:
        parsed = urlparse(origin)
        host, path = parsed.hostname, parsed.path
    else:
        host_path = origin.rsplit(":", 1)
        if len(host_path) != 2:
            raise ValueError(f"Cannot parse GitHub origin URL: {origin}")
        host = host_path[0].rsplit("@", 1)[-1]
        path = host_path[1]
    parts = [part for part in path.removesuffix(".git").split("/") if part]
    if host != "github.com" or len(parts) != 2:
        raise ValueError(f"Origin must identify a GitHub owner/repository: {origin}")
    return f"{parts[0]}/{parts[1]}"


def tag_commit(tag):
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"refs/tags/{tag}^{{commit}}"],
        cwd=ROOT, text=True, capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(f"Create a local Git tag for {tag} at the recorded training commit first")
    return result.stdout.strip()


def current_champion(tag, temporary, repository):
    command = ["gh", "release", "list", "--repo", repository,
               "--exclude-drafts", "--exclude-pre-releases", "--json", "tagName,isLatest"]
    releases = json.loads(subprocess.check_output(command, text=True))
    if any(release["tagName"] == tag for release in releases):
        raise ValueError(f"GitHub Release {tag} already exists")
    if not releases:
        return None
    latest = [release["tagName"] for release in releases if release["isLatest"]]
    if len(latest) != 1:
        raise ValueError("GitHub did not return a unique latest formal release")
    champion_dir = temporary / "champion"
    champion_dir.mkdir()
    subprocess.run(["gh", "release", "download", latest[0], "--repo", repository,
                    "--pattern", "driver.onnx", "--dir", str(champion_dir)], check=True)
    return {"tag": latest[0], "sha256": file_reference(champion_dir / "driver.onnx")["sha256"]}


def check_scenarios(results, scenarios):
    for scenario in scenarios:
        row = results.get(scenario.name, {})
        if row.get("matches") != 2 * TEST_PAIRS:
            raise ValueError(f"{scenario.name} does not have the required {2 * TEST_PAIRS} matches")
        if scenario.drill != "match" and row.get("drillRounds") != 2 * TEST_PAIRS:
            raise ValueError(f"{scenario.name} does not have the required {2 * TEST_PAIRS} drills")


def check_report(report, metadata, artifacts, training_metadata_hash, champion):
    if report.get("conditions") != benchmark_conditions():
        raise ValueError("The report does not use the fixed release benchmark conditions")
    if report.get("candidate", {}).get("sha256") != artifacts["driver.onnx"]:
        raise ValueError("The packaged ONNX differs from the evaluated ONNX")
    if (report.get("training_metadata") or {}).get("sha256") != training_metadata_hash:
        raise ValueError("The candidate metadata differs from the evaluated metadata")
    if not committed(report.get("sources")):
        raise ValueError("The benchmark requires clean Git sources")

    baseline_scenarios = tuple(scenario for rival in FIXED_OPPONENTS for scenario in matches(rival)) + DODGE
    candidate = report["candidate_results"]
    baseline = report.get("baseline_results")
    if champion is None:
        if report.get("baseline") is not None or baseline is not None:
            raise ValueError("The first release should not require an external baseline")
        check_scenarios(candidate, baseline_scenarios)
    else:
        if not report.get("baseline") or baseline is None:
            raise ValueError(f"Run the benchmark against release {champion['tag']} first")
        if report["baseline"]["sha256"] != champion["sha256"]:
            raise ValueError(f"Run the benchmark against release {champion['tag']} first")
        check_scenarios(candidate, baseline_scenarios + matches("champion"))
        check_scenarios(baseline, baseline_scenarios)

    gates = qualify(candidate, baseline, report.get("training_start_dodge"))
    if not (report.get("pass") is True and all(all(group.values()) for group in gates.values() if group)):
        raise ValueError("The candidate did not clear the release benchmark")
    if not release_budget_met(metadata) or report.get("release_eligible") is not True:
        raise ValueError("The run did not complete the recorded standard or scratch budget")


def format_notes(tag, metadata, report, champion):
    sources = metadata.get("sources", {})
    training = sources.get("training", {})
    game = sources.get("game", {})
    env = metadata.get("environment", {})
    pkgs = env.get("packages", {})
    args = metadata.get("arguments", {})
    progress = metadata.get("progress", {})
    inputs = metadata.get("inputs", {})
    artifacts = metadata.get("artifacts", {})
    results = report["candidate_results"]

    lines = [
        f"# {tag}",
        "",
        "## 代码与训练环境",
        f"- 训练仓库提交：`{training.get('commit', 'unknown')}`",
        f"- 游戏仓库提交：`{game.get('commit', 'unknown')}`",
        f"- 训练档位：`{args.get('preset', 'unknown')}`（PPO {progress.get('ppo_rounds', '?')} 轮，每组 {args.get('matches', '?')} 场，采样 {progress.get('sampled_decisions', '?')} 步，更新 {progress.get('optimizer_updates', '?')} 次）",
        f"- 运行环境：Python `{env.get('python', '?')}` / torch `{pkgs.get('torch', '?')}` / Godot `{env.get('godot', '?')}` / .NET `{env.get('dotnet_sdk', '?')}`",
        f"- 起点权重：`{inputs.get('init', {}).get('sha256', '从零随机初始化')}`",
        f"- 模型指纹：`driver.onnx` `{artifacts.get('driver.onnx', '?')}` / `driver.pt` `{artifacts.get('driver.pt', '?')}`",
        "",
        "## 独立复测结果",
        f"- 对照基线：`{champion['tag']}`（`{champion['sha256'][:12]}`）" if champion else "- 对照基线：首版基线（无前代 Release）",
    ]
    if champion:
        for mode, label in (("classic", "经典模式"), ("items", "道具模式")):
            row = results[f"champion-{mode}"]
            lines.append(f"- 对阵 {champion['tag']}（{label}）：{row['wins']}/{row['matches']} 胜，{row['draws']} 平")
    for rival, rlabel in (("guard", "守点"), ("ambush", "伏击")):
        for mode, mlabel in (("classic", "经典"), ("items", "道具")):
            row = results[f"{rival}-{mode}"]
            lines.append(f"- {rlabel}（{mlabel}）：{row['wins']}/{row['matches']} 胜")
    dodge = report.get("candidate_dodge", {})
    harm = report.get("candidate_self_harm", {})
    lines.append(f"- 混合躲弹存活率：{dodge.get('survival_rate', 0):.2%}（{dodge.get('drillPassed', 0)}/{dodge.get('drillRounds', 0)}）")
    for mode, mlabel in (("classic", "经典"), ("items", "道具")):
        if mode in harm:
            lines.append(f"- 每百回合自伤（{mlabel}）：{harm[mode]['self_hits_per_100']:.2f}")
    return "\n".join(lines) + "\n"


def prepare_release(candidate, summary, tag, output, repo=None):
    if output.exists():
        raise ValueError(f"The release output already exists: {output}")
    target_commit = tag_commit(tag)
    report = json.loads(summary.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".model-release-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        package = temporary / "package"
        package.mkdir()
        for name in ("driver.onnx", "driver.pt", "metadata.json"):
            shutil.copyfile(candidate / name, package / name)
        metadata_path = package / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        initial = metadata.get("initial_run", metadata)
        if not committed(metadata.get("sources")) or not committed(initial.get("sources")):
            raise ValueError("The recording must identify clean training and game commits")

        training_commit = metadata["sources"]["training"]["commit"]
        if target_commit != training_commit:
            raise ValueError(f"{tag} must point to the training commit {training_commit}")
        artifacts = {name: file_reference(package / name)["sha256"] for name in ("driver.onnx", "driver.pt")}
        if metadata.get("artifacts") != artifacts:
            raise ValueError("The checkpoint or ONNX does not match its training metadata")

        repository = repository_from_origin(repo)
        champion = current_champion(tag, temporary, repository)
        check_report(report, metadata, artifacts, file_reference(metadata_path)["sha256"], champion)
        report["release"] = {"tag": tag, "training_commit": training_commit, "champion": champion}
        write_json(package / "summary.json", report)
        (package / "RELEASE_NOTES.md").write_text(format_notes(tag, metadata, report, champion), encoding="utf-8")
        package.rename(output)

    print(f"发布包    {output}")
    print(f"训练提交  {training_commit}（{tag}）")
    print(f"发布命令  gh release create {tag} --repo {repository} --verify-tag "
          f"--notes-file {output / 'RELEASE_NOTES.md'} "
          f"{output / 'driver.onnx'} {output / 'driver.pt'} {output / 'metadata.json'} {output / 'summary.json'}")
    return output


def main():
    configure_terminal()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--repo", help="GitHub owner/repository (defaults to the origin remote)")
    args = parser.parse_args()
    try:
        output = args.out or ROOT / "runs" / "release" / args.tag
        prepare_release(args.candidate, args.summary, args.tag, output, args.repo)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
