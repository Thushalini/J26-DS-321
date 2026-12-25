"""
Step 3e: Human ground truth for drift on REAL team windows (PP II panel feedback).

validate_drift.py plants drift, so its truth is known but its windows are partly built by us.
Here two raters judge real 30-day windows of the research repos, without seeing the detector's
answer, and the detector is scored against their (agreed) labels - same workflow as the stage labels.

  0. python -m component2.drift.drift_labelling make     (first time)
       -> data/labelling/drift_plans.csv: one row per research repo. The research blueprints were
          INFERRED from early activity, so they cannot be the truth. Read each repo's README / report /
          first notebook and write what the team SAID it would predict, use and measure
          (target, algorithm, metric, where you found it). Leave a row empty to skip that repo.
          The 'suggested_*' columns are only the inferred values, as a hint.
  1. python -m component2.drift.drift_labelling make     (again, once drift_plans.csv is filled)
       -> data/labelling/drift_rater1.csv, drift_rater2.csv (same items) and
          data/labelling/drift_windows/item_NNN.txt (the window's texts to read)
     Each rater fills, per row:
       drift       yes | no | no_evidence  (did the team's work move AWAY from the planned value?)
       severity    optional and not scored: none | minor | moderate | significant
       changed_to  what they moved to (e.g. xgboost), empty if no drift
     Mentions that only compare with / remove another option do NOT count as drift, and neither do
     extra models or metrics next to the planned one.
  2. python -m component2.drift.drift_labelling score
       -> Cohen's Kappa between raters, data/labelling/drift_to_resolve.csv for disagreements
          (fill 'final', save as drift_resolved.csv, run again), then the detector vs the gold
          labels, once for the drift score (yes = severity minor or worse) and once for the state
          (yes = replaced, no = followed / extended): confusion matrix, precision / recall / F1, every FP and FN
          -> data/results/drift_human_results.csv
"""
import argparse
import csv
import json
import random
from collections import Counter
from datetime import timedelta

from sklearn.metrics import cohen_kappa_score

from component2.api.contract import clean_blueprint
from component2.config import BLUEPRINT_DIR, LABEL_DIR
from component2.db import connect
from component2.drift.detect_drift import (DIMENSIONS, judge_decision, off_plan_terms, parse_ts,
                                           read_evidence, score_dimension, texts_of)
from component2.drift.mentions import count_mentions
from component2.drift.evaluate_drift import RESULTS_DIR
from component2.labelling.load_ratings import kappa_meaning, read_csv_any_encoding
from component2.research_teams import research_team_ids

SEED = 42
WINDOW_DAYS = 30
WINDOWS_PER_TEAM = 3            # the latest window and the two before it
MAX_TEXTS = 200                 # per window file (random sample if there are more)
TEXT_CHARS = 400
WINDOW_DIR = LABEL_DIR / "drift_windows"
FIELDS = ["item_no", "team_id", "window_start", "window_end", "dimension", "planned", "texts_file",
          "drift", "severity", "changed_to", "notes"]
DRIFT_VALUES = {"yes", "no", "no_evidence"}


PLANS_FILE = LABEL_DIR / "drift_plans.csv"


def inferred_plan(team_id):
    path = BLUEPRINT_DIR / f"{team_id}.json"
    try:
        return clean_blueprint(json.loads(path.read_text(encoding="utf-8")))["plan"]
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {d: None for d in DIMENSIONS}


def write_plans_template(teams):
    with open(PLANS_FILE, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["team_id", "repo_url", "target", "algorithm", "metric", "found_in",
                    "suggested_target", "suggested_algorithm", "suggested_metric"])
        for team in teams:
            hint = inferred_plan(team)
            w.writerow([team, "https://github.com/" + team.replace("__", "/", 1), "", "", "", "",
                        hint["target"] or "", hint["algorithm"] or "", hint["metric"] or ""])


def human_plans():
    """{team_id: {dim: value or None}} for the repos a person wrote a plan for."""
    plans = {}
    for row in read_csv_any_encoding(PLANS_FILE):
        plan = {d: (row.get(d) or "").strip() or None for d in DIMENSIONS}
        if any(plan.values()):
            plans[row["team_id"]] = plan
    return plans


def windows_of(conn, team_id):
    """[(start, end, texts)] for the last WINDOWS_PER_TEAM 30-day windows that have activity."""
    rows = conn.execute("SELECT ts, text, source, meta FROM activities WHERE team_id = ? ORDER BY ts",
                        (team_id,)).fetchall()
    if not rows:
        return []
    out, end = [], parse_ts(rows[-1][0])
    for _ in range(WINDOWS_PER_TEAM):
        start = end - timedelta(days=WINDOW_DAYS)
        inside = [r for r in rows if start <= parse_ts(r[0]) <= end]
        if inside:
            out.append((start, end, texts_of(inside)))
        end = start
    return out


def make():
    conn = connect()
    teams = [t for t in research_team_ids(conn) if "__" in t]          # owner__repo = a public repo
    if not PLANS_FILE.exists():
        write_plans_template(teams)
        print(f"Step 0: fill the plan of each repo from its README / report in {PLANS_FILE}, then run 'make' again.")
        return
    plans = human_plans()
    if not plans:
        print(f"No plans filled in {PLANS_FILE} yet.")
        return
    rng = random.Random(SEED)
    WINDOW_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    for team in teams:
        plan = plans.get(team)
        if plan is None:
            continue
        for start, end, texts in windows_of(conn, team):
            shown = texts if len(texts) <= MAX_TEXTS else rng.sample(texts, MAX_TEXTS)
            name = f"item_{len(items) // len(DIMENSIONS) + 1:03d}.txt"
            (WINDOW_DIR / name).write_text(
                f"team: {team}\nwindow: {start:%Y-%m-%d} .. {end:%Y-%m-%d}\n"
                f"plan: target={plan['target']}, algorithm={plan['algorithm']}, metric={plan['metric']}\n"
                f"texts: {len(shown)} of {len(texts)}\n\n"
                + "\n\n".join(f"--- {i + 1}\n{t[:TEXT_CHARS]}" for i, t in enumerate(shown)), encoding="utf-8")
            for dim in DIMENSIONS:
                items.append({"item_no": len(items) + 1, "team_id": team,
                              "window_start": f"{start:%Y-%m-%dT%H:%M:%SZ}", "window_end": f"{end:%Y-%m-%dT%H:%M:%SZ}",
                              "dimension": dim, "planned": plan[dim] or "", "texts_file": name,
                              "drift": "", "severity": "", "changed_to": "", "notes": ""})
    for rater in ("drift_rater1", "drift_rater2"):
        path = LABEL_DIR / f"{rater}.csv"
        if path.exists():
            print(f"{path.name} already exists - not overwritten (delete it to make a new sample)")
            continue
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(items)
    print(f"{len(items)} items ({len(items) // len(DIMENSIONS)} windows) -> {LABEL_DIR}, texts in {WINDOW_DIR}")


def read_rater(name):
    out = {}
    for row in read_csv_any_encoding(LABEL_DIR / f"{name}.csv"):
        drift = (row.get("drift") or "").strip().lower()
        if drift in DRIFT_VALUES:
            out[row["item_no"]] = {**row, "drift": drift,
                                   "changed_to": (row.get("changed_to") or "").strip().lower()}
    return out


def predict(conn, item):
    """Both methods on exactly this window: {"score" / "state": (drift, named)} and the details to save."""
    rows = conn.execute("SELECT ts, text, source, meta FROM activities WHERE team_id = ? AND ts >= ? AND ts <= ? "
                        "ORDER BY ts", (item["team_id"], item["window_start"], item["window_end"])).fetchall()
    dim, planned = item["dimension"], item["planned"] or None
    seen = count_mentions(texts_of(rows))[dim]
    score, sev, _, why = score_dimension(dim, planned, seen)
    off = off_plan_terms(dim, planned, seen) if score is not None else {}
    v = judge_decision(dim, planned, read_evidence(rows))
    return ({"score": ("no_evidence" if score is None else ("yes" if sev != "none" else "no"),
                       max(off, key=off.get) if off else ""),
             "state": ({"replaced": "yes", "followed": "no", "extended": "no"}.get(v["state"], "no_evidence"),
                       v["changed_to"] or "")},
            {"drift_score": score, "severity": sev, "score_explanation": why,
             "state": v["state"], "state_reason": v["state_reason"]})


def score():
    r1, r2 = read_rater("drift_rater1"), read_rater("drift_rater2")
    both = sorted(set(r1) & set(r2), key=int)
    if not both:
        print("No items labelled by both raters yet.")
        return
    a, b = [r1[i]["drift"] for i in both], [r2[i]["drift"] for i in both]
    k = cohen_kappa_score(a, b)
    print(f"Items labelled by both raters: {len(both)}, raw agreement {sum(x == y for x, y in zip(a, b)) / len(both):.1%}")
    print(f"Cohen's Kappa (drift yes/no/no_evidence): {k:.3f}  ({kappa_meaning(k)})")

    gold = {i: r1[i] for i in both if r1[i]["drift"] == r2[i]["drift"]}
    resolved = LABEL_DIR / "drift_resolved.csv"
    if resolved.exists():
        for row in read_csv_any_encoding(resolved):
            final = (row.get("final") or "").strip().lower()
            if final in DRIFT_VALUES and row["item_no"] in r1:
                gold[row["item_no"]] = {**r1[row["item_no"]], "drift": final}
    open_items = [i for i in both if i not in gold]
    if open_items:
        with open(LABEL_DIR / "drift_to_resolve.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["item_no", "team_id", "dimension", "planned", "texts_file", "rater1", "rater2", "final"])
            for i in open_items:
                w.writerow([i, r1[i]["team_id"], r1[i]["dimension"], r1[i]["planned"], r1[i]["texts_file"],
                            r1[i]["drift"], r2[i]["drift"], ""])
        print(f"{len(open_items)} disagreements -> {LABEL_DIR / 'drift_to_resolve.csv'} (left out until resolved)")

    conn = connect()
    rows = []
    for i, g in gold.items():
        predictions, details = predict(conn, g)
        row = {"item_no": i, "team_id": g["team_id"], "window_end": g["window_end"], "dimension": g["dimension"],
               "planned": g["planned"], "gold_drift": g["drift"], "gold_changed_to": g["changed_to"]}
        for method, (drift, named) in predictions.items():
            row.update({f"{method}_drift": drift, f"{method}_named": named,
                        f"{method}_outcome": outcome(g["drift"], drift)})
        rows.append({**row, **details})
    for method in ("score", "state"):
        report(rows, method)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "drift_human_results.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Every item (filter score_outcome / state_outcome = FP / FN for the error analysis) -> {out}")


def report(rows, method):
    """Prints one method's result. An item where the method gave no answer ('no_evidence') counts as 'no'."""
    graded = [r for r in rows if r["gold_drift"] != "no_evidence"]
    c = Counter(r[f"{method}_outcome"] for r in graded)
    tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
    print(f"\nDrift {method} vs gold ({len(graded)} items where the raters saw evidence; "
          f"{len(rows) - len(graded)} gold 'no_evidence' items left out):")
    print(f"  confusion: TP {tp}  FP {fp}  FN {fn}  TN {tn}   "
          f"(no answer: {sum(r[f'{method}_drift'] == 'no_evidence' for r in graded)}, counted as 'no')")
    if graded:
        print(f"  accuracy {(tp + tn) / len(graded):.2f}  precision {tp / (tp + fp) if tp + fp else float('nan'):.2f}  "
              f"recall {tp / (tp + fn) if tp + fn else float('nan'):.2f}  F1 {2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float('nan'):.2f}")
    ident = [r for r in graded if r[f"{method}_outcome"] == "TP" and r["gold_changed_to"]]
    if ident:
        print(f"  identification: named the same new option as the raters in "
              f"{sum(r[f'{method}_named'] == r['gold_changed_to'] for r in ident)}/{len(ident)} true detections")


def outcome(gold, pred):
    if gold == "no_evidence":
        return "agree_no_evidence" if pred == "no_evidence" else "detector_found_evidence"
    g, p = gold == "yes", pred == "yes"
    return {(True, True): "TP", (False, True): "FP", (True, False): "FN", (False, False): "TN"}[(g, p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    {"make": make, "score": score}[ap.parse_args().step]()


if __name__ == "__main__":
    main()
