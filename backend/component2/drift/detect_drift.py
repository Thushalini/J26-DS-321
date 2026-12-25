"""
Step 3b: Drift detector (FR05, FR06).

For each team and each blueprint decision (target / algorithm / metric):
  1. Collect what the team mentioned in the recent window (mentions.py): commit messages,
     notebook cells, chat AND the code lines each commit added to .py / .R files.
  2. Compare each mentioned term with the planned value using MiniLM
     cosine similarity. A term counts as "on plan" if similarity >= MATCH_AT
     (so "RF" or "RandomForestClassifier" still match "Random Forest").
  3. drift score = share of mentions that are NOT on plan  (0 = on plan, 1 = fully off plan)
  4. severity from the score, plus a one-line "what changed" explanation.
  5. Next to the score, ONE state per decision (judge_decision), because the score also goes up when a
     team only compares its planned model with baselines or reports extra metrics:
       followed     the planned value is used and nothing else
       extended     the planned value is used, plus others  -> the team did not leave its plan
       replaced     the planned value is gone, and the last REPLACED_AFTER or more commits
                    that show this decision use only other options  -> the team left its plan
       no_evidence  nothing found, too little to say it was replaced, or a planned target (or a name
                    without a pattern) that was never found, so it may just be written differently
       no_plan      the blueprint has no value for this decision
     "Gone" is not assumed when the planned value is certainly still in the code: it is in a notebook
     cell (stored cells are the current ones) or in a file no later commit touched. Chat is not used
     for the state: talking about XGBoost is not using it.

The state does not change the score or the severity: Components 3 and 4 read those as before.
Known limit of the state: only ADDED lines are stored. If a team keeps the planned model in a .py file and
adds other models to that same file in 3+ later commits, it can look replaced. Commit snapshots would settle that.

If a team has no blueprint file (public GitHub repos don't), one is INFERRED
from the first 40% of its timeline: "what they did early on = what they planned".

One model or several: a blueprint can also list PARTS, each a folder with its own plan
(e.g. one model per component). Every commit, notebook cell and changed code file then goes to
the part whose folder it is in and is compared with THAT part's plan; chat, and commits spread
over several parts, are compared with the project's plan. Files listed under `ignore` (code that
only lists algorithm names, like keyword lists) are skipped. Without parts it works as before.
A blueprint file that can't be read is NOT replaced: every decision is reported as 'no_plan'
until someone fixes it (api/contract.py describes what a valid blueprint looks like).

Run from backend:
    python -m component2.drift.detect_drift            (all teams, last 30 days of each)
    python -m component2.drift.detect_drift --days 14
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from fnmatch import fnmatch

from component2.api.contract import PART_SEPARATOR, clean_blueprint
from component2.config import BLUEPRINT_DIR
from component2.db import connect, save_drift
from component2.drift.mentions import count_mentions, find_mentions, normalise_target
from component2.embedder import embed
from component2.research_teams import research_team_ids

DIMENSIONS = ("target", "algorithm", "metric")
MATCH_AT = 0.75                 # cosine similarity needed to count as "same thing"
SEVERITY = [(0.20, "none"), (0.40, "minor"), (0.60, "moderate"), (1.01, "significant")]
REPLACED_AFTER = 3              # commits in a row without the plan before it counts as replaced.
                                # Provisional: to be chosen on the development repos, never on the test repos
MAX_FILES_LISTED = 50           # load_github keeps at most this many file names per commit
EARLY_SHARE = 0.40              # first 40% of a timeline is used to infer a blueprint


def parse_ts(ts):
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")


def severity_of(score):
    for limit, name in SEVERITY:
        if score < limit:
            return name


def texts_of(rows):
    """rows: (ts, text, source, meta). A commit's changed code files are joined into ONE text,
    so a name used in several files of the same commit counts once, like in a commit message."""
    texts, code = [], defaultdict(list)
    for _, text, source, meta in rows:
        if source == "code_change":
            code[json.loads(meta or "{}").get("commit")].append(text)
        else:
            texts.append(text)
    return texts + ["\n".join(files) for files in code.values()]


def load_or_infer_blueprint(team_id, rows):
    """-> (clean blueprint {"plan", "parts", "ignore"}, source)."""
    path = BLUEPRINT_DIR / f"{team_id}.json"
    if path.exists():
        try:
            bp = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            print(f"WARNING: {path.name} is not valid JSON - drift reported as 'no_plan' until it is fixed")
            return clean_blueprint(None), "invalid_file"
        return clean_blueprint(bp), "file"

    early = rows[: max(1, int(len(rows) * EARLY_SHARE))]
    seen = count_mentions(texts_of(early))
    planned = {d: (seen[d].most_common(1)[0][0] if seen[d] else None) for d in DIMENSIONS}
    BLUEPRINT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"team_id": team_id, "_inferred_from_early_activity": True,
                                **{d: {"name": planned[d]} for d in DIMENSIONS}}, indent=2),
                    encoding="utf-8")
    return clean_blueprint(planned), "inferred"


def is_ignored(path, ignore):
    return any(path == pattern or path.startswith(pattern + "/") or fnmatch(path, pattern) for pattern in ignore)


def part_of(path, parts):
    """Name of the part whose folder holds this file (the deepest folder wins), or None."""
    inside = [p for p in parts if path == p["path"] or path.startswith(p["path"] + "/")]
    return max(inside, key=lambda p: len(p["path"]))["name"] if inside else None


def split_by_part(rows, parts, ignore):
    """rows: (ts, text, source, meta) -> {part name or None (= the project): rows}, ignored files left out.
    A commit goes to the part most of its (not ignored) files are in; a tie or no files -> the project."""
    groups = defaultdict(list)
    for row in rows:
        _, _, source, meta = row
        meta = json.loads(meta or "{}")
        if source == "commit":
            files = meta.get("files") or []
            kept = [f for f in files if not is_ignored(f, ignore)]
            if files and not kept:
                continue                                  # only touched ignored files
            votes = Counter(part_of(f, parts) for f in kept).most_common(2)
            tie = len(votes) == 2 and votes[0][1] == votes[1][1]
            groups[votes[0][0] if votes and not tie else None].append(row)
            continue
        path = meta.get("file") or meta.get("notebook")
        if path and is_ignored(path, ignore):
            continue
        groups[part_of(path, parts) if path else None].append(row)
    return groups


def planned_names(dim, planned):
    """The plan in the same short form as mentions, e.g. 'Random Forest Classifier' -> {'random forest'}."""
    if dim == "target":
        return {normalise_target(planned)}
    return set(find_mentions(planned)[dim])


def off_plan_terms(dim, planned, seen: Counter):
    """{term: count} of the mentioned terms that are NOT the plan.
    On plan = same short name, OR close enough in meaning (MiniLM)."""
    terms = list(seen)
    vectors = embed([planned] + terms)
    sims = vectors[1:] @ vectors[0]                    # cosine similarity (vectors are normalised)
    known = planned_names(dim, planned)
    return {t: seen[t] for t, s in zip(terms, sims) if t not in known and s < MATCH_AT}


def score_dimension(dim, planned, seen: Counter):
    """Returns (drift_score, severity, top_seen_term, explanation)."""
    if not planned:
        return None, "no_plan", None, "Blueprint has no value for this decision."
    if not seen:
        return None, "no_evidence", None, f"Nothing mentioned about it in this window (plan: {planned})."

    total = sum(seen.values())
    off_plan = off_plan_terms(dim, planned, seen)
    score = round(sum(off_plan.values()) / total, 3)
    sev = severity_of(score)
    top = seen.most_common(1)[0][0]
    if off_plan:
        main_new = max(off_plan, key=off_plan.get)
        why = (f"{score:.0%} of {total} mentions are off plan; most common: '{main_new}' "
               f"({off_plan[main_new]}x) instead of planned '{planned}'.")
    else:
        why = f"All {total} mentions match the planned '{planned}'."
    return score, sev, top, why


def read_evidence(rows, all_rows=None):
    """rows: (ts, text, source, meta) -> [(ts, text, mentions, kept)] in time order, without chat.
    kept = this code is certainly still in the project: a notebook cell (stored cells are the current
    ones), or added to a file that no later commit in all_rows (default: rows) touched."""
    last_touch, touched_anything = {}, ""
    for ts, _, source, meta in all_rows if all_rows is not None else rows:
        meta = json.loads(meta or "{}")
        if source == "commit":
            files = meta.get("files") or []
            if meta.get("n_files", len(files)) > MAX_FILES_LISTED:      # the list is cut: could be any file
                touched_anything = max(touched_anything, ts)
        else:
            files = [meta["file"]] if source == "code_change" and meta.get("file") else []
        for f in files:
            last_touch[f] = max(last_touch.get(f, ""), ts)

    evidence = []
    for ts, text, source, meta in sorted(rows, key=lambda r: r[0]):
        if source == "chat":
            continue
        path = json.loads(meta or "{}").get("file")
        kept = source == "notebook_cell" or (
            source == "code_change" and bool(path) and ts >= max(last_touch.get(path, ""), touched_anything))
        evidence.append((ts, text, find_mentions(text), kept))
    return evidence


def _literal(planned):
    """Finds a plan that mentions.py has no pattern for, e.g. 'TabNet' in 'TabNet(n_d=8)'."""
    words = [re.escape(w) for w in re.split(r"[\s_\-]+", planned.strip()) if w]
    return re.compile(r"(?<!\w)" + r"[\s_\-]*".join(words) + r"(?!\w)", re.I)


def _steps(dim, planned, evidence):
    """What each commit shows about one decision: [{"ts", "on", "kept", "off": Counter}] in time order.
    A commit's message, code files and cells share its timestamp, so together they are ONE step."""
    off_plan = off_plan_terms(dim, planned, sum((found[dim] for _, _, found, _ in evidence), Counter()))
    literal = None if planned_names(dim, planned) else _literal(planned)
    steps = {}
    for ts, text, found, kept in evidence:
        off = Counter({t: 1 for t in found[dim] if t in off_plan})
        on = len(off) < len(found[dim]) or bool(literal and literal.search(text))
        if on or off:
            step = steps.setdefault(ts, {"ts": ts, "on": False, "kept": False, "off": Counter()})
            step["on"] |= on
            step["kept"] |= on and kept
            step["off"] |= off                      # each option counts once per commit
    return list(steps.values())


def _after_plan(steps):
    """The steps after the last one that uses the planned value (all of them if it is never used)."""
    last = max((i for i, s in enumerate(steps) if s["on"]), default=-1)
    return steps[last + 1:]


def _verdict(state, why, changed_to=None, departed_at=None):
    return {"state": state, "state_reason": why, "changed_to": changed_to, "departed_at": departed_at}


def _commits(n):
    return f"{n} commit" + ("" if n == 1 else "s")


def judge_decision(dim, planned, evidence, history=None):
    """Followed, extended, replaced, no_evidence or no_plan (see the top of this file).
    evidence: read_evidence() of the window. history: the same for the whole project so far, only used
    to date the departure when the planned value was last used before the window started."""
    if not planned:
        return _verdict("no_plan", "Blueprint has no value for this decision.")
    steps = _steps(dim, planned, evidence)
    if not steps:
        return _verdict("no_evidence", f"Nothing found about it in this window (plan: {planned}).")

    used = sum(s["on"] for s in steps)
    off = sum((s["off"] for s in steps), Counter())
    after = _after_plan(steps)
    others = ", ".join(f"'{t}'" for t, _ in off.most_common(3))

    if used and not off:
        return _verdict("followed", f"Planned '{planned}' is used in {_commits(used)}, and nothing else.")
    if used and (len(after) < REPLACED_AFTER or any(s["kept"] for s in steps)):
        why = f"Planned '{planned}' is still used ({_commits(used)}). Also seen: {others}. Using more options is not leaving the plan."
        if after:
            why += f" It was not in the latest {_commits(len(after))} that show this decision."
        return _verdict("extended", why)

    # From here on the planned value is not in use any more, or was not seen in this window at all
    past = _steps(dim, planned, history) if history is not None else steps
    last_use = max((s["ts"] for s in past if s["on"]), default=None)
    # Algorithms and metrics have known names, so "never seen" means something. A target can be written in
    # ways the patterns miss (y = labels), so one that was never seen may simply not have been found.
    if last_use is None and (dim == "target" or not planned_names(dim, planned)):
        return _verdict("no_evidence", f"Planned '{planned}' was not found in the work, but it may be written in a way "
                                       f"this check cannot recognise, so it cannot tell whether it was replaced. "
                                       f"Seen: {others}.")
    if len(after) < REPLACED_AFTER:
        return _verdict("no_evidence", f"Planned '{planned}' was not seen, but only {_commits(len(after))} "
                                       f"{'shows' if len(after) == 1 else 'show'} this decision ({others}). "
                                       f"At least {REPLACED_AFTER} are needed to call it replaced.")
    departed = _after_plan(past)[0]["ts"]
    changed_to = sum((s["off"] for s in after), Counter()).most_common(1)[0][0]
    began = f"was last used on {last_use[:10]}" if last_use else "was never seen in the work"
    return _verdict("replaced", f"Planned '{planned}' {began}. {_commits(len(after))} without it in this "
                                f"window use other options, mostly '{changed_to}'.", changed_to, departed)


def detect_team(conn, team_id, days, planned=None):
    """planned: the app's blueprint (real teams): {dimension: value}, optionally with "parts" and "ignore".
    None = blueprint file or inferred (research teams).
    Returns one result per dimension for the project, plus one per dimension for every part
    (dimension "<part name>::algorithm", and "part" set to the part's name)."""
    rows = conn.execute("SELECT ts, text, source, meta FROM activities WHERE team_id = ? ORDER BY ts",
                        (team_id,)).fetchall()
    if not rows:
        return []
    if planned is None:
        blueprint, bp_source = load_or_infer_blueprint(team_id, rows)
    else:
        blueprint, bp_source = clean_blueprint(planned), "app"
    window_end = parse_ts(rows[-1][0])
    window_start = window_end - timedelta(days=days)
    history = split_by_part(rows, blueprint["parts"], blueprint["ignore"])
    recent = split_by_part([r for r in rows if parse_ts(r[0]) >= window_start],
                           blueprint["parts"], blueprint["ignore"])

    results = []
    plans = [(None, blueprint["plan"])] + [(p["name"], p["plan"]) for p in blueprint["parts"]]
    for part, plan in plans:
        seen = count_mentions(texts_of(recent.get(part, [])))
        evidence = read_evidence(history.get(part, []), rows)
        recent_evidence = [e for e in evidence if parse_ts(e[0]) >= window_start]
        for dim in DIMENSIONS:
            score, sev, top, why = score_dimension(dim, plan[dim], seen[dim])
            results.append({"team_id": team_id, "window_end": rows[-1][0],
                            "dimension": f"{part}{PART_SEPARATOR}{dim}" if part else dim, "part": part,
                            "planned": plan[dim], "seen_top": top, "drift_score": score,
                            "severity": sev, "explanation": why, "blueprint": bp_source,
                            **judge_decision(dim, plan[dim], recent_evidence, evidence)})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30, help="size of the recent window")
    ap.add_argument("--team", help="only this team_id")
    args = ap.parse_args()

    conn = connect()
    teams = [args.team] if args.team else research_team_ids(conn)   # real teams: buddy.sync
    for team in teams:
        results = detect_team(conn, team, args.days)
        save_drift(conn, results)
        print(f"\n{team}  (blueprint: {results[0]['blueprint'] if results else '-'})")
        for r in results:
            score = "  -  " if r["drift_score"] is None else f"{r['drift_score']:.2f}"
            print(f"  {r['dimension']:<10} {r['severity']:<12} {score}  {r['explanation']}")
            print(f"  {'':<10} {r['state']:<12}        {r['state_reason']}")


if __name__ == "__main__":
    main()