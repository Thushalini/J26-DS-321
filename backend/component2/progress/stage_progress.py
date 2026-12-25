"""
Stage progress: how much of each stage's checklist the team has covered, over the WHOLE project.

    percent of a stage = tasks done / tasks that apply to this project

A task is done when the repository shows evidence of it (checklist.py) or the team ticked it. The team can also say
a found task is not finished, or that a task does not apply (it then leaves the calculation).
This is a different question from service.stage_breakdown (the share of recent WORK per stage), which C4 uses and
which stays as it is.

A team can add its own tasks to a stage (never a new stage: the 7 stages are fixed everywhere). They are ticked by hand
and counted separately, so the percentage always means the same checklist for every team.

What it does NOT show: quality. `fillna` in the code shows that missing values were worked on, not that it was done well.
"todo" from the repository means "not found": only the first part of each commit's added code is stored, and some
tasks happen outside GitHub, so the team's tick always wins over the automatic result.
"""
import json
import re
import secrets
from collections import defaultdict
from functools import lru_cache

from component2.api.contract import clean_blueprint, utc_now, TS_FORMAT
from component2.config import STAGES
from component2.drift.detect_drift import is_ignored
from component2.progress.checklist import CHECKLIST, SOURCE, TASK_IDS

MARKS = ("done", "not_done", "not_applicable")
MAX_CUSTOM_PER_STAGE = 10
MAX_CUSTOM_LABEL = 80
TEST_FILE = re.compile(r"(^|/)tests?/|(^|/)test_[^/]*$|_test\.py$|(^|/)conftest\.py$", re.I)
_TRIPLE = re.compile(r'""".*?"""|\'\'\'.*?\'\'\'', re.S)
_QUOTED_OR_COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|#[^\n]*')


@lru_cache(maxsize=None)
def _compiled(patterns, ignore_case):
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.I if ignore_case else 0) if patterns else None


def code_only(text):
    """Code without docstrings, comments and quoted text: a word list like ["fillna(", "SMOTE("] is not evidence."""
    return _QUOTED_OR_COMMENT.sub(lambda m: "" if m.group().startswith("#") else '""', _TRIPLE.sub('""', text))


def read_repo(rows, ignore=()):
    """rows: (ts, text, source, meta) in time order -> {"code" / "commit" / "path": [(text, ts, file)]}.
    Test files count as file names only: what a test calls is not the project's own work."""
    out, paths = defaultdict(list), {}
    for ts, text, source, meta in rows:
        meta = json.loads(meta or "{}")
        file = meta.get("file") or meta.get("notebook")
        if source == "commit":
            out["commit"].append((text.split("\nFiles: ")[0], ts, None))
            for f in meta.get("files") or []:
                paths.setdefault(f, ts)
        elif source in ("code_change", "notebook_cell"):
            if file:
                paths.setdefault(file, ts)
            if meta.get("cell_type", "code") != "code" or (file and (TEST_FILE.search(file) or is_ignored(file, ignore))):
                continue
            body = text.partition("\n")[2] if source == "code_change" and text.startswith("File: ") else text
            out["code"].append((code_only(body), ts, file))
    out["path"] = [(f, ts, f) for f, ts in paths.items() if not is_ignored(f, ignore)]
    return out


def find_evidence(task, repo, plan):
    """The first thing in the repository that shows this task was worked on, or None."""
    if task.get("from_plan") and plan.get(task["from_plan"]):
        return {"found": f"{task['from_plan']}: {plan[task['from_plan']]}", "file": None, "date": None, "kind": "plan"}
    for kind in ("code", "path", "commit"):
        pattern = _compiled(tuple(task.get(kind, ())), kind != "code")
        if pattern is None:
            continue
        for text, ts, file in repo[kind]:
            m = pattern.search(text)
            if m:
                found = " ".join(m.group().split("(")[0].split()).strip(". =")[:60]
                return {"found": file if kind == "path" else found, "file": file, "date": ts[:10], "kind": kind}
    return None


def _summary(tasks):
    counted = [t for t in tasks if t["status"] != "not_applicable"]
    done = sum(t["status"] == "done" for t in counted)
    return {"done": done, "total": len(counted), "percent": round(100 * done / len(counted)) if counted else None}


def _count(tasks):
    return {"done": sum(t["done"] for t in tasks), "total": len(tasks)}


def build_progress(rows, plan=None, ignore=(), marks=None, custom=None):
    """The card's data. marks: {task_id: "done" | "not_done" | "not_applicable"} set by the team.
    custom: {stage: [{"id", "label", "done"}]}, the team's own tasks. They never change a percentage."""
    repo, marks, custom, stages = read_repo(rows, ignore), marks or {}, custom or {}, []
    for stage in STAGES:
        tasks = []
        for task in CHECKLIST[stage]:
            evidence, mark = find_evidence(task, repo, plan or {}), marks.get(task["id"])
            status = {"done": "done", "not_done": "todo", "not_applicable": "not_applicable"}.get(
                mark, "done" if evidence else "todo")
            tasks.append({"id": task["id"], "label": task["label"], "source": task["source"], "status": status,
                          "mark": mark, "evidence": evidence,
                          "visible_in_repo": any(task.get(k) for k in ("code", "commit", "path", "from_plan"))})
        own = custom.get(stage, [])
        stages.append({"stage": stage, **_summary(tasks), "tasks": tasks, "custom": _count(own), "custom_tasks": own})
    return {"checklist": {"status": "draft", "source": SOURCE},
            "overall": {**_summary([t for s in stages for t in s["tasks"]]),
                        "custom": _count([t for s in stages for t in s["custom_tasks"]])},
            "custom_limits": {"per_stage": MAX_CUSTOM_PER_STAGE, "label": MAX_CUSTOM_LABEL}, "stages": stages}


# ---------- Database ----------

def team_marks(conn, team_id):
    rows = conn.execute("SELECT task_id, mark FROM stage_task_marks WHERE team_id = ?", (team_id,)).fetchall()
    return {task: mark for task, mark in rows if task in TASK_IDS and mark in MARKS}


def save_mark(conn, team_id, task_id, mark, user_id):
    """mark None removes the team's answer, so the automatic result is used again."""
    if task_id not in TASK_IDS or (mark is not None and mark not in MARKS):
        raise ValueError("unknown task or mark")
    if mark is None:
        conn.execute("DELETE FROM stage_task_marks WHERE team_id = ? AND task_id = ?", (team_id, task_id))
    else:
        conn.execute("INSERT INTO stage_task_marks (team_id, task_id, mark, marked_by, marked_at) VALUES (?, ?, ?, ?, ?) "
                     "ON CONFLICT (team_id, task_id) DO UPDATE SET mark = excluded.mark, "
                     "marked_by = excluded.marked_by, marked_at = excluded.marked_at",
                     (team_id, task_id, mark, user_id, utc_now().strftime(TS_FORMAT)))
    conn.commit()


def team_custom_tasks(conn, team_id):
    """{stage: [{"id", "label", "done"}]}, oldest first."""
    out = defaultdict(list)
    for task_id, stage, label, done in conn.execute(
            "SELECT task_id, stage, label, done FROM stage_custom_tasks WHERE team_id = ? "
            "ORDER BY created_at, task_id", (team_id,)).fetchall():
        out[stage].append({"id": task_id, "label": label, "done": bool(done)})
    return out


def _clean_label(label, stage, own):
    """The name to save. ValueError (shown to the team) if it is empty, too long or already in this stage."""
    label = " ".join(label.split())
    if not label:
        raise ValueError("Give the task a name.")
    if len(label) > MAX_CUSTOM_LABEL:
        raise ValueError(f"Keep the task name to {MAX_CUSTOM_LABEL} characters.")
    if label.casefold() in {t["label"].casefold() for t in [*CHECKLIST[stage], *own]}:
        raise ValueError("This stage already has a task with that name.")
    return label


def add_custom_task(conn, team_id, stage, label, user_id):
    if stage not in STAGES:
        raise ValueError("Tasks can only be added to one of the 7 stages.")
    own = team_custom_tasks(conn, team_id)[stage]
    label = _clean_label(label, stage, own)
    if len(own) >= MAX_CUSTOM_PER_STAGE:
        raise ValueError(f"A stage can have up to {MAX_CUSTOM_PER_STAGE} tasks of your own.")
    task_id, ts = f"custom_{secrets.token_hex(8)}", utc_now().strftime(TS_FORMAT)
    conn.execute("INSERT INTO stage_custom_tasks (task_id, team_id, stage, label, done, created_by, created_at, "
                 "updated_by, updated_at) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)",
                 (task_id, team_id, stage, label, user_id, ts, user_id, ts))
    conn.commit()
    return task_id


def update_custom_task(conn, team_id, task_id, user_id, label=None, done=None):
    """Renames and / or ticks one of the team's own tasks. LookupError if this team has no such task."""
    for stage, own in team_custom_tasks(conn, team_id).items():
        task = next((t for t in own if t["id"] == task_id), None)
        if task:
            break
    else:
        raise LookupError(task_id)
    if label is not None:
        label = _clean_label(label, stage, [t for t in own if t is not task])
    conn.execute("UPDATE stage_custom_tasks SET label = ?, done = ?, updated_by = ?, updated_at = ? "
                 "WHERE team_id = ? AND task_id = ?",
                 (task["label"] if label is None else label, int(task["done"] if done is None else done),
                  user_id, utc_now().strftime(TS_FORMAT), team_id, task_id))
    conn.commit()


def delete_custom_task(conn, team_id, task_id):
    """LookupError if this team has no such task."""
    deleted = conn.execute("DELETE FROM stage_custom_tasks WHERE team_id = ? AND task_id = ?", (team_id, task_id)).rowcount
    conn.commit()
    if not deleted:
        raise LookupError(task_id)


def team_progress(conn, team_id, blueprint=None):
    """None if the team has no repository activity yet (only chat, or nothing)."""
    rows = conn.execute("SELECT ts, text, source, meta FROM activities WHERE team_id = ? AND source != 'chat' "
                        "ORDER BY ts", (team_id,)).fetchall()
    if not rows:
        return None
    bp = clean_blueprint(blueprint)
    return build_progress(rows, bp["plan"], bp["ignore"], team_marks(conn, team_id),
                          team_custom_tasks(conn, team_id))
