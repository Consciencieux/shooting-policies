"""Check a model against the current champion and prepare a GitHub Release package."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from tankdriver.experiment import TEST_PAIRS, file_reference, release_budget_met, write_json
from tankdriver.paths import ROOT
from tankdriver.tasks.benchmark import (
    DODGE, FIXED_OPPONENTS, benchmark_conditions, committed, matches, qualify,
)

REPOSITORY = "Consciencieux/shooting-policies"


def tag_commit(tag):
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"refs/tags/{tag}^{{commit}}"],
        cwd=ROOT, text=True, capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(f"Create a local Git tag for {tag} at the recorded training commit first")
    return result.stdout.strip()


def current_champion(tag, temporary, initial_baseline: Path | None = None):
    command = ["gh", "release", "list", "--repo", REPOSITORY,
               "--exclude-drafts", "--exclude-pre-releases", "--json", "tagName,isLatest"]
    releases = json.loads(subprocess.check_output(command, text=True))
    if any(release["tagName"] == tag for release in releases):
        raise ValueError(f"GitHub Release {tag} already exists")
    if not releases:
        if initial_baseline is None:
            raise ValueError("Supply --initial-baseline with the ONNX used for the first release benchmark")
        return {"tag": None, "sha256": file_reference(initial_baseline)["sha256"]}
    if initial_baseline is not None:
        raise ValueError("--initial-baseline is only available before the first formal release")

    latest = [release["tagName"] for release in releases if release["isLatest"]]
    if len(latest) != 1:
        raise ValueError("GitHub did not return a unique latest formal release")
    champion_dir = temporary / "champion"
    champion_dir.mkdir()
    subprocess.run(["gh", "release", "download", latest[0], "--repo", REPOSITORY,
                    "--pattern", "driver.onnx", "--dir", str(champion_dir)], check=True)
    return {"tag": latest[0], "sha256": file_reference(champion_dir / "driver.onnx")["sha256"]}


def check_scenarios(results, scenarios):
    for scenario in scenarios:
        row = results.get(scenario.name, {})
        if row.get("matches") != 2 * TEST_PAIRS:
            raise ValueError(f"{scenario.name} does not have the required {2 * TEST_PAIRS} matches")
        if scenario.drill != "match" and row.get("drillRounds") != 2 * TEST_PAIRS:
            raise ValueError(f"{scenario.name} does not have the required {2 * TEST_PAIRS} drills")


def check_report(report, metadata, artifacts, training_metadata_hash):
    if report.get("conditions") != benchmark_conditions():
        raise ValueError("The report does not use the fixed release benchmark conditions")
    if report.get("candidate", {}).get("sha256") != artifacts["driver.onnx"]:
        raise ValueError("The packaged ONNX differs from the evaluated ONNX")
    if (report.get("training_metadata") or {}).get("sha256") != training_metadata_hash:
        raise ValueError("The candidate metadata differs from the evaluated metadata")
    if not report.get("baseline") or not committed(report.get("sources")):
        raise ValueError("The benchmark requires a baseline and clean Git sources")

    baseline_scenarios = tuple(scenario for rival in FIXED_OPPONENTS for scenario in matches(rival)) + DODGE
    candidate, baseline = report["candidate_results"], report["baseline_results"]
    check_scenarios(candidate, baseline_scenarios + matches("champion"))
    check_scenarios(baseline, baseline_scenarios)
    gates = qualify(candidate, baseline)
    if not (report.get("pass") is True and all(all(group.values()) for group in gates.values() if group)):
        raise ValueError("The candidate did not clear the release benchmark")
    if not release_budget_met(metadata) or report.get("release_eligible") is not True:
        raise ValueError("The run did not complete the recorded standard or scratch budget")


def prepare_release(candidate, summary, tag, output, *, initial_baseline: Path | None = None):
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
        check_report(report, metadata, artifacts, file_reference(metadata_path)["sha256"])

        champion = current_champion(tag, temporary, initial_baseline)
        if report["baseline"]["sha256"] != champion["sha256"]:
            opponent = f"release {champion['tag']}" if champion["tag"] else "the specified initial baseline"
            raise ValueError(f"Run the benchmark against {opponent} first")
        report["release"] = {"tag": tag, "training_commit": training_commit, "champion": champion}
        write_json(package / "summary.json", report)
        package.rename(output)

    print(f"发布包  {output}")
    print(f"训练提交  {training_commit}（{tag}）")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--initial-baseline", type=Path, help="ONNX used as the opponent for the first release")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        output = args.out or ROOT / "runs" / "release" / args.tag
        prepare_release(args.candidate, args.summary, args.tag, output, initial_baseline=args.initial_baseline)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
