"""
Things a scheduled refresh found that need a person, without failing the run.

Each refresh starts on a fresh runner, so the file only ever holds this run's
findings. The workflow's "Report items needing review" step opens (or updates)
one GitHub issue from it, and closes that issue once a run finds nothing.
"""
import os

PATH = "review/needs_review.md"


def add(heading: str, lines: list, path: str = PATH) -> None:
    """Append one section of bullet points to the review file."""
    if not lines:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"### {heading}\n\n")
        f.writelines(f"- {line}\n" for line in lines)
        f.write("\n")
