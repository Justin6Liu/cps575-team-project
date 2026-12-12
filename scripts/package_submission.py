"""Build the CPS 575 code ZIP from the current worktree."""
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist" / "cps575-code.zip"
DIRECTORIES = ("evaluation", "finetune", "experiments", "results", "submissions")
FILES = (
    ".env.example", ".python-version", "README.md", "PROJECT.md", "FINETUNE.md",
    "EXPERIMENTS.md", "TEAM_PROGRESS.md", "PERFORMANCE_REVIEW.md",
    "pyproject.toml", "requirements.txt", "uv.lock", "tinker_tutorial.ipynb",
    "submission.json", "scripts/package_submission.py",
)


def main():
    # Include version-controlled experiment inputs and results, reading edits from disk.
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *DIRECTORIES], cwd=ROOT
    )
    paths = sorted([p.decode() for p in listing.split(b"\0") if p] + list(FILES))
    OUTPUT.parent.mkdir(exist_ok=True)
    temp = OUTPUT.with_suffix(".tmp")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(ROOT / path, path)
        for source, name in (
            ("experiments/scale1/sft_results.json", "sft_results.json"),
            ("submission.json", "extension_results.json"),
        ):
            archive.write(ROOT / source, name)
    temp.replace(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
