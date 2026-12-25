"""
Component 2 - Data collection, part 2: clone each candidate repo and save
its commit history (with the lines each commit added to .py / .R files)
and notebook cells as JSON.

Each notebook cell also gets the sha of the commit that wrote it (see cell_history),
so a cell is credited to the person who wrote it, not whoever touched the notebook last.

Run from the backend folder (after search_repos):
    python -m component2.collect.extract_repos
    python -m component2.collect.extract_repos --refresh     (re-extract repos already done)
Output (one folder per repo):
    component2/data/raw_data/<owner>__<repo>/commits.json
    component2/data/raw_data/<owner>__<repo>/notebooks.json
"""
import argparse
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import git  # GitPython
import nbformat

from component2.config import CANDIDATES_FILE, CLONE_DIR, RAW_DATA_DIR

MAX_REPOS = 40
CODE_FILES = ("*.py", "*.R")     # code files read line by line (notebooks are read cell by cell instead)
MAX_CODE_CHARS = 4000            # per file per commit; MiniLM and the drift patterns only need the start


def safe_name(full_name):
    return full_name.replace("/", "__")


def force_delete(path):
    """Windows marks files inside .git as read-only, so a normal delete fails.
    This makes them writable first, then deletes."""
    def make_writable_and_retry(func, p, exc_info):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if path.exists():
        shutil.rmtree(path, onerror=make_writable_and_retry)


def clone_repo(clone_url, dest_path):
    force_delete(dest_path)
    subprocess.run(["git", "clone", "--quiet", clone_url, str(dest_path)],
                   check=True, timeout=300)


def extract_code_added(repo_path):
    """sha -> {code file: the lines that commit ADDED to it}, from one git call for the whole history.
    Merge commits show no diff here, which is what we want (their changes are in the branch commits)."""
    out = subprocess.run(["git", "-C", str(repo_path), "log", "--no-renames", "--unified=0", "-p",
                          "--format=\x1e%H", "--", *CODE_FILES],
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    added = {}
    for record in out.split("\x1e")[1:]:
        sha, _, patch = record.partition("\n")
        files, current = {}, None
        for line in patch.splitlines():
            if line.startswith("+++ "):
                current = line[6:] if line.startswith("+++ b/") else None     # "+++ /dev/null" = file deleted
            elif current and line.startswith("+") and line[1:].strip():
                files.setdefault(current, []).append(line[1:])
        if files:
            added[sha] = {path: "\n".join(lines)[:MAX_CODE_CHARS] for path, lines in files.items()}
    return added


def extract_stats(repo_path):
    """sha -> (files changed, insertions, deletions), from one git call for the whole history.
    Same numbers as GitPython's commit.stats (a merge is compared with its first parent), which starts git per commit."""
    out = subprocess.run(["git", "-C", str(repo_path), "-c", "log.showRoot=true", "log", "--numstat", "--no-renames",
                          "--diff-merges=first-parent", "--format=\x1e%H"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    stats = {}
    for record in out.split("\x1e")[1:]:
        sha, _, body = record.partition("\n")
        rows = [line.split("\t", 2) for line in body.split("\n") if line.count("\t") >= 2]
        added, removed = (sum(int(r[i]) for r in rows if r[i] != "-") for i in (0, 1))       # "-" = binary file
        stats[sha] = ([r[2] for r in rows], added, removed)
    return stats


def extract_commits(repo_path):
    code_added = extract_code_added(repo_path)
    all_stats = extract_stats(repo_path)
    repo = git.Repo(repo_path)
    commits = []
    for commit in repo.iter_commits():
        if commit.hexsha in all_stats:
            files_changed, insertions, deletions = all_stats[commit.hexsha]
        else:                                   # git too old for --diff-merges (before 2.31): ask commit by commit
            try:
                stats = commit.stats
                files_changed = list(stats.files.keys())
                insertions, deletions = stats.total["insertions"], stats.total["deletions"]
            except Exception:
                files_changed, insertions, deletions = [], 0, 0
        commits.append({
            "sha": commit.hexsha,
            "author_name": commit.author.name,
            "author_email": commit.author.email,
            "timestamp": commit.committed_datetime.isoformat(),
            "message": commit.message.strip(),
            "files_changed": files_changed,
            "insertions": insertions,
            "deletions": deletions,
            "code_added": code_added.get(commit.hexsha, {}),
        })
    repo.close()  # release file handles so Windows can delete the clone
    return commits


def cell_history(repo, rel_path):
    """Cell-level 'git blame': cell text -> sha of the OLDEST commit whose version of
    the notebook already contains exactly that text (= who wrote the cell as it is now, and when).
    Renames are not followed, so cells older than a rename get the rename commit."""
    first_seen = {}
    for commit in reversed(list(repo.iter_commits(paths=rel_path))):    # oldest first
        try:
            raw = (commit.tree / rel_path).data_stream.read().decode("utf-8")
            old_nb = nbformat.reads(raw, as_version=4)
        except Exception:
            continue                                   # file missing or unreadable in this version
        for c in old_nb.cells:
            first_seen.setdefault(c.source.strip(), commit.hexsha)
    return first_seen


def extract_notebooks(repo_path):
    repo = git.Repo(repo_path)
    notebooks = []
    for nb_path in Path(repo_path).rglob("*.ipynb"):
        if ".ipynb_checkpoints" in str(nb_path):
            continue
        try:
            nb = nbformat.read(nb_path, as_version=4)
        except Exception as e:
            print(f"    Skipped unreadable notebook {nb_path.name}: {e}")
            continue
        rel_path = nb_path.relative_to(repo_path).as_posix()   # forward slashes, like git
        first_seen = cell_history(repo, rel_path)
        cells = [{"cell_type": c.cell_type, "source": c.source, "sha": first_seen.get(c.source.strip())}
                 for c in nb.cells]
        notebooks.append({
            "path": rel_path,
            "n_cells": len(cells),
            "cells": cells,
        })
    repo.close()  # release file handles so Windows can delete the clone
    return notebooks


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true",
                    help="extract again even if a repo was already extracted (e.g. to add cell dates)")
    args = ap.parse_args()

    with open(CANDIDATES_FILE, encoding="utf-8") as f:
        candidates = json.load(f)

    CLONE_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    total = min(len(candidates), MAX_REPOS)

    for i, repo_info in enumerate(candidates[:MAX_REPOS], start=1):
        full_name = repo_info["full_name"]
        name = safe_name(full_name)
        out_path = RAW_DATA_DIR / name
        if (out_path / "commits.json").exists() and not args.refresh:
            print(f"[{i}/{total}] {full_name}: already extracted, skipping")
            continue
        print(f"[{i}/{total}] Processing {full_name}")

        clone_path = CLONE_DIR / name
        try:
            clone_repo(repo_info["clone_url"], clone_path)
        except Exception as e:
            print(f"  Clone failed: {e}")
            continue

        out_path.mkdir(parents=True, exist_ok=True)
        try:
            commits = extract_commits(clone_path)
            save_json(commits, out_path / "commits.json")
            print(f"  Extracted {len(commits)} commits")
        except Exception as e:
            print(f"  Commit extraction failed: {e}")

        try:
            notebooks = extract_notebooks(clone_path)
            save_json(notebooks, out_path / "notebooks.json")
            print(f"  Extracted {len(notebooks)} notebooks")
        except Exception as e:
            print(f"  Notebook extraction failed: {e}")

        force_delete(clone_path)

    print(f"\nDone. Raw data saved under {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()