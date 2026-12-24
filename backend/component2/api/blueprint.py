"""
Blueprint v2 (Part A, step 1): the plan a team declares, in a form drift detection can check.

v1 (contract.clean_blueprint) holds the three decisions (target, algorithm, metric), `parts` and `ignore`.
v2 adds, as a separate `spec` next to those, what Part A needs to judge a commit against the plan:

    problem_type   binary_classification, regression, ...           (one of PROBLEM_TYPES)
    algorithms     every planned model, not only one                ["LogisticRegression", "XGBoost"]
    validation     how the model is evaluated                       "stratified_5fold + 20% holdout"
    datasets       data files the plan uses                         ["telco_churn.csv"]
    components     what the team will build                         ["cleaning", "eda", "model", "api"]
    start          project start (UTC); milestone weeks count from it
    milestones     {"model_v1": 8} (week 8) or {"model_v1": "2026-11-20"} (a date)
    versions       approved changes of the plan. An approved change is a PIVOT, not drift:
                   [{"effective_from": "2026-11-01", "reason": "...", "metric": "roc auc"}]

Same rule as the rest of the contract: anything invalid is dropped (never guessed) and, if you pass a
`problems` list, the reason is added to it. `python -m component2.api.blueprint FILE.json` shows both.

Not versioned yet: `parts` (each part's plan) and `ignore`. Member names (the PDF's `stage_owners`) are left
out on purpose: C2 only stores anonymised member ids.
"""
import json
import re
import sys
from datetime import datetime, timedelta, timezone

from component2.api.contract import MAX_PLAN_LENGTH, TS_FORMAT, clean_blueprint, clean_plan, parse_ts

PROBLEM_TYPES = {"binary_classification", "multiclass_classification", "multilabel_classification",
                 "regression", "clustering", "time_series_forecasting", "anomaly_detection",
                 "recommendation", "object_detection", "text_generation", "other"}
MAX_ALGORITHMS, MAX_DATASETS, MAX_COMPONENTS, MAX_MILESTONES, MAX_VERSIONS = 10, 20, 20, 20, 50
MAX_REASON = 300
VERSIONED_FIELDS = ("target", "algorithms", "metric", "problem_type", "validation", "datasets")
EMPTY_FIELDS = {"target": None, "algorithms": [], "metric": None, "problem_type": None,
                "validation": None, "datasets": []}


# ---------- small cleaners ----------

def parse_when(value):
    """'2026-11-01', '2026-11-01T10:00:00Z' or an offset form -> naive UTC datetime. None if it is not a date."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    dt = parse_ts(value)
    if dt:
        return dt
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc).replace(tzinfo=None) if dt.tzinfo else dt


def _text(value, limit=MAX_PLAN_LENGTH):
    value = value.strip() if isinstance(value, str) else None
    return value if value and len(value) <= limit else None


def _list_of_text(raw, limit_n, where, problems, label, key=None):
    """A list of short texts (or {"name": ...} entries), no duplicates (case ignored), at most `limit_n`."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        problems.append(f"{where}{label}: must be a list, ignored")
        return []
    out, seen = [], set()
    for item in raw:
        name = _text(item.get("name") if isinstance(item, dict) else item)
        if name is None:
            problems.append(f"{where}{label}: {str(item)[:40]!r} is not a short text, dropped")
        elif name.lower() not in seen and len(out) < limit_n:
            seen.add(name.lower())
            out.append(name)
    return out


def clean_problem_type(value):
    name = re.sub(r"[\s\-]+", "_", value.strip().lower()) if isinstance(value, str) else None
    return name if name in PROBLEM_TYPES else None


def _count(value, low, high):
    return value if isinstance(value, int) and not isinstance(value, bool) and low <= value <= high else None


def clean_validation(value):
    """'stratified_5fold + 20% holdout' or {"folds": 5, "holdout": 0.2, "stratified": true}
    -> {"text", "folds", "holdout" (0-1), "stratified"}; None when nothing usable is there."""
    given = value if isinstance(value, dict) else {"text": value}
    text = _text(given.get("text"))
    folds = _count(given.get("folds"), 2, 100)
    holdout = given.get("holdout")
    stratified = given.get("stratified") if isinstance(given.get("stratified"), bool) else None
    if text:
        if folds is None and (m := re.search(r"(\d+)\s*-?\s*fold", text, re.I)):
            folds = _count(int(m.group(1)), 2, 100)
        if holdout is None and (m := re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:hold-?out|test|validation)", text, re.I)):
            holdout = float(m.group(1)) / 100
        if stratified is None and re.search(r"stratif", text, re.I):
            stratified = True
    if isinstance(holdout, bool) or not isinstance(holdout, (int, float)):
        holdout = None
    elif 1 < holdout < 100:                      # given as a percentage
        holdout = holdout / 100
    if holdout is not None and not 0 < holdout < 1:
        holdout = None
    if not (text or folds or holdout):
        return None
    return {"text": text, "folds": folds, "holdout": holdout, "stratified": stratified}


def _fields(raw, problems, where=""):
    """The plan fields that are present AND valid in `raw` (a base blueprint or one version)."""
    out = {}
    plan = clean_plan(raw)
    for d in ("target", "metric"):
        if plan[d]:
            out[d] = plan[d]
        elif raw.get(d) not in (None, ""):
            problems.append(f"{where}{d}: not a short text, ignored")
    if "algorithms" in raw:
        algorithms = _list_of_text(raw["algorithms"], MAX_ALGORITHMS, where, problems, "algorithms")
    else:
        algorithms = [plan["algorithm"]] if plan["algorithm"] else []
    if algorithms:
        out["algorithms"] = algorithms
    if raw.get("problem_type") is not None:
        problem_type = clean_problem_type(raw["problem_type"])
        if problem_type:
            out["problem_type"] = problem_type
        else:
            problems.append(f"{where}problem_type: {str(raw['problem_type'])[:40]!r} is not one of PROBLEM_TYPES, ignored")
    if raw.get("validation") is not None:
        validation = clean_validation(raw["validation"])
        if validation:
            out["validation"] = validation
        else:
            problems.append(f"{where}validation: nothing usable in it, ignored")
    datasets = _list_of_text(raw.get("datasets"), MAX_DATASETS, where, problems, "datasets")
    if datasets:
        out["datasets"] = datasets
    return out


def _week(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value == int(value):
        return int(value) if 1 <= value <= 104 else None
    m = re.fullmatch(r"\s*(?:week\s*)?(\d{1,3})\s*", value, re.I) if isinstance(value, str) else None
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 104 else None


def clean_milestones(raw, start, problems):
    """{name: week number | date | {"week": n, "due": date}} -> {name: {"week": n or None, "due": UTC ts or None}}.
    A week with a project `start` gets the due date: the END of that week (start + 7 x n days)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        problems.append("milestones: must be an object {name: week or date}, ignored")
        return {}
    out = {}
    for name, value in raw.items():
        name = _text(name, 60)
        if isinstance(value, dict):
            week, due = _week(value.get("week")), parse_when(value.get("due") or value.get("date"))
        else:
            week = _week(value)
            due = None if week else parse_when(value)
        if due is None and week and start:
            due = start + timedelta(days=7 * week)
        if name is None or (week is None and due is None):
            problems.append(f"milestones: {str(name or '?')[:40]!r} has no valid week or date, dropped")
        elif len(out) < MAX_MILESTONES:
            out[name] = {"week": week, "due": due.strftime(TS_FORMAT) if due else None}
    return out


def clean_versions(raw, problems):
    """Approved plan changes, oldest first: [{"effective_from", "reason", <the changed fields>}].
    Same shape in and out, so a cleaned blueprint can be cleaned again."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        problems.append("versions: must be a list, ignored")
        return []
    out = []
    for i, v in enumerate(raw[:MAX_VERSIONS]):
        where = f"versions[{i}]."
        when = parse_when(v.get("effective_from")) if isinstance(v, dict) else None
        if when is None:
            problems.append(f"{where}effective_from: missing or not a date, version dropped")
            continue
        changes = _fields(v, problems, where)
        if not changes:
            problems.append(f"{where}: changes nothing, version dropped")
            continue
        out.append({"effective_from": when.strftime(TS_FORMAT), "reason": _text(v.get("reason"), MAX_REASON), **changes})
    return sorted(out, key=lambda v: v["effective_from"])


# ---------- the blueprint ----------

def clean_spec(raw, problems=None):
    """The v2 part of a blueprint (see the module text). Always has every key."""
    problems = [] if problems is None else problems
    raw = raw if isinstance(raw, dict) else {}
    start = parse_when(raw.get("start"))
    if raw.get("start") is not None and start is None:
        problems.append("start: not a date, ignored (milestone weeks cannot become dates)")
    return {**EMPTY_FIELDS, **_fields(raw, problems),
            "components": [re.sub(r"\s+", "_", c.lower()) for c in
                           _list_of_text(raw.get("components"), MAX_COMPONENTS, "", problems, "components")],
            "start": start.strftime(TS_FORMAT) if start else None,
            "milestones": clean_milestones(raw.get("milestones"), start, problems),
            "versions": clean_versions(raw.get("versions"), problems)}


def clean_blueprint_v2(raw, problems=None):
    """clean_blueprint (plan, parts, ignore: unchanged) plus `spec`."""
    return {**clean_blueprint(raw), "spec": clean_spec(raw, problems)}


def check_blueprint(raw):
    """Why parts of a blueprint were ignored ([] = all of it was used)."""
    problems = []
    clean_spec(raw, problems)
    return problems


def _replay(spec):
    """Yield (version number, version, fields before it, fields after it) for each approved version."""
    state = {k: spec[k] for k in VERSIONED_FIELDS}
    for n, version in enumerate(spec["versions"], start=1):
        before = dict(state)
        state.update({k: version[k] for k in VERSIONED_FIELDS if k in version})
        yield n, version, before, dict(state)


def plan_at(blueprint, ts):
    """The plan in force at `ts` (UTC text or datetime): the original plan with every version whose
    `effective_from` is not later than `ts` applied, oldest first.
    -> {"version": 0 = original, "since": ts or None, target, algorithm (first planned, as in v1),
        algorithms, metric, problem_type, validation, datasets}."""
    when = ts if isinstance(ts, datetime) else parse_when(ts)
    if when is None:
        raise ValueError(f"ts {ts!r} is not a date")
    spec = blueprint["spec"]
    state, number, since = {k: spec[k] for k in VERSIONED_FIELDS}, 0, None
    for number_, version, _, after in _replay(spec):
        if parse_ts(version["effective_from"]) > when:
            break
        state, number, since = after, number_, version["effective_from"]
    return {"version": number, "since": since, **state,
            "algorithm": state["algorithms"][0] if state["algorithms"] else None}


def pivots(blueprint):
    """The approved changes, as drift detection needs them to tell a pivot from silent drift:
    [{"version", "effective_from", "reason", "changes": [{"field", "from", "to"}]}] (only real changes)."""
    out = []
    for n, version, before, after in _replay(blueprint["spec"]):
        changes = [{"field": f, "from": before[f], "to": after[f]} for f in VERSIONED_FIELDS if before[f] != after[f]]
        if changes:
            out.append({"version": n, "effective_from": version["effective_from"],
                        "reason": version["reason"], "changes": changes})
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python -m component2.api.blueprint FILE.json")
    with open(sys.argv[1], encoding="utf-8") as f:
        raw = json.load(f)
    problems = []
    blueprint = clean_blueprint_v2(raw, problems)
    print(json.dumps(blueprint, indent=2))
    print("\n" + ("\n".join(f"- {p}" for p in problems) if problems else "No problems: all of it was used."))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
