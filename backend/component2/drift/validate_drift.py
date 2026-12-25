"""
Step 3d: Systematic validation of the drift detector (PP II panel feedback).

evaluate_drift.py builds its test texts from the same phrases the detector's patterns were written
for, so it can only show that the detector works on what it already knows. This script tests it on
text it was NOT built from, against stronger baselines, and logs every false positive / false
negative with its likely cause.

Experiments (the truth is known in every window because we choose what goes in it)
  E1 real_text      : windows made of REAL commit / notebook / code texts from the research repos.
                      Texts that mention only algorithm (or metric) a are mixed with real texts that
                      mention only b, plus real texts that mention neither (noise).
                      Scenarios: on_plan, gradual (early reference window on plan),
                      off_from_start (the team never followed the plan), sparse (only 3 mentions).
  E2 unseen_phrasing: the same design, written with phrasings, typos and library calls the
                      detector's patterns were NOT written for -> how often drift is MISSED (FN).
  E3 hard_negative  : on-plan windows where the team only COMPARES with another model
                      ("beats the XGBoost baseline") -> how often drift is wrongly REPORTED (FP).
  E4 timeline       : 12 weeks of real texts, the team switches from week 6 on; the detector runs
                      every week on the last 3 weeks -> false alarms before the switch, detection delay.
  (Human-labelled real windows: drift/drift_labelling.py.)

Methods (all judge the same windows)
  ours        : detect_drift.score_dimension (short names + MiniLM meaning); drift if score >= 0.20
                NOTE: this tests the drift SCORE only, not the state (detect_drift.judge_decision). For the
                state a mix of planned and other options is not drift, so the truth of E1 / E2 does not fit it.
  ours_no_sem : ablation - our short names only, MiniLM switched off
  exact       : the plan's words must appear literally in the text
  fuzzy       : plan vs each mentioned name by string similarity (difflib ratio >= 0.80)
  dist_shift  : what generic drift monitors do (Evidently / NannyML style): compare the recent
                window's mention distribution with an early REFERENCE window (Jensen-Shannon
                distance >= 0.20). It never looks at the plan.

Metrics: accuracy, precision, recall, F1, false-positive rate, false-negative rate (drift yes/no),
severity accuracy and macro-F1, mean absolute error of the score, identification accuracy (did it
name the term the team really switched to). 95% bootstrap confidence intervals over SEEDS runs.

Run from backend:
    python -m component2.drift.validate_drift
Output (component2/data/results/):
    drift_validation_summary.csv    one row per experiment x method
    drift_validation_errors.csv     every FP / FN of our method, with texts and likely cause
    drift_validation_timeline.csv   E4, one row per timeline x method
"""
import csv
import difflib
import random
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import f1_score

import component2.drift.detect_drift as detector
from component2.db import connect
from component2.drift.detect_drift import off_plan_terms, severity_of, texts_of
from component2.drift.evaluate_drift import CASES, RESULTS_DIR
from component2.drift.mentions import find_mentions
from component2.research_teams import research_team_ids

SEEDS = [1, 2, 3, 4, 5]
REPEATS = 3                     # windows per (term, scenario, share) and seed
DRIFT_AT = 0.20                 # severity "minor" or worse = drift
FUZZY_AT = 0.80
MIN_POOL = 8                    # a term needs this many real texts to be used as a plan
N_BOOT = 1000
METHODS = ["ours", "ours_no_sem", "exact", "fuzzy", "dist_shift"]

# E2: ways of writing each term that the patterns in mentions.py were NOT written for
# (some are still caught, some are not - that is the point)
UNSEEN = {
    "algorithm": {
        "random forest": ["Random-Forest tuned with 300 trees", "randomforrest model trained",
                          "ensemble of bagged decision trees", "sklearn.ensemble.RandomForestRegressor()"],
        "xgboost": ["extreme gradient boosting on the features", "xg-boost booster trained",
                    "import xgboost as xg", "dmlc boosted trees, depth 6"],
        "logistic regression": ["logit model fitted", "LogReg baseline", "sm.Logit(y, X).fit()",
                                "logistic reg. with L2 penalty"],
        "svm": ["support-vector classifier", "LinearSVC() on tf-idf", "kernel SVM with C=10",
                "SVC(probability=True)"],
        "knn": ["k nearest neighbours, k=7", "nearest-neighbour classifier", "KNeighborsRegressor(5)"],
        "decision tree": ["DecisionTreeRegressor(max_depth=5)", "CART tree depth 5", "decision-tree pruning"],
        "neural network": ["torch.nn.Linear layers", "deep net with 3 layers", "tf.keras.Sequential model"],
        "linear regression": ["OLS fit with statsmodels", "Ridge(alpha=1.0)", "linear reg on log price"],
    },
    "metric": {
        "f1-score": ["F-measure on test", "f1 macro = 0.77", "fbeta_score(y, p, beta=1)"],
        "accuracy": ["acc = 0.91", "balanced_accuracy_score(y, p)", "correct classification rate 88%"],
        "roc auc": ["area under the curve 0.87", "AUROC improved", "roc-auc on holdout"],
        "rmse": ["root-mean-square error 3.1", "RMSLE on test", "sqrt(mean_squared_error(y, p))"],
        "mae": ["mean abs error went down", "L1 error on validation", "MAE = 2.4"],
        "recall": ["sensitivity of the positive class", "true positive rate 0.8", "recall_score(y, p)"],
    },
}

# E3: the team mentions another model or metric but does NOT use it
COMPARISON = ["compared {a} with {b}: {a} wins", "{b} baseline was worse than our model",
              "dropped {b}, back to {a}", "{a} beats the {b} baseline by 3%", "removed old {b} code"]


# ---------------------------------------------------------------- helpers

def plan_ways(dim, term):
    """How a blueprint might write this term."""
    return CASES.get(dim, {}).get(term, ([term.title(), term.upper()], []))[0]


def display(dim, term):
    return plan_ways(dim, term)[0]


def truth_of(n_off, n_total):
    share = n_off / n_total if n_total else 0.0
    return share, severity_of(share)


_embed_cache = {}
_real_embed = detector.embed


def cached_embed(texts):
    missing = [t for t in dict.fromkeys(texts) if t not in _embed_cache]
    if missing:
        for t, v in zip(missing, _real_embed(missing)):
            _embed_cache[t] = v
    return np.stack([_embed_cache[t] for t in texts])


detector.embed = cached_embed

_mention_cache = {}


def mentions_of(text):
    """find_mentions, remembered per text (the same real texts are reused in many windows)."""
    if text not in _mention_cache:
        _mention_cache[text] = find_mentions(text)
    return _mention_cache[text]


def count(texts):
    total = {"target": Counter(), "algorithm": Counter(), "metric": Counter()}
    for t in texts:
        for dim, c in mentions_of(t).items():
            total[dim].update(c)
    return total


# ---------------------------------------------------------------- methods
# each: (dim, planned, texts, ref_texts) -> (score or None, off-plan term it names or None)

def m_ours(dim, planned, texts, ref):
    seen = count(texts)[dim]
    if not seen:
        return None, None
    off = off_plan_terms(dim, planned, seen)
    return sum(off.values()) / sum(seen.values()), (max(off, key=off.get) if off else None)


def m_ours_no_sem(dim, planned, texts, ref):
    keep, detector.MATCH_AT = detector.MATCH_AT, 1.01         # nothing is "close in meaning"
    try:
        return m_ours(dim, planned, texts, ref)
    finally:
        detector.MATCH_AT = keep


def m_exact(dim, planned, texts, ref):
    about = [t for t in texts if mentions_of(t)[dim]]
    if not about:
        return None, None
    off = [t for t in about if planned.lower() not in t.lower()]
    named = Counter(term for t in off for term in mentions_of(t)[dim])
    return len(off) / len(about), (named.most_common(1)[0][0] if named else None)


def m_fuzzy(dim, planned, texts, ref):
    seen = count(texts)[dim]
    if not seen:
        return None, None
    off = {t: c for t, c in seen.items()
           if difflib.SequenceMatcher(None, planned.lower(), t).ratio() < FUZZY_AT}
    return sum(off.values()) / sum(seen.values()), (max(off, key=off.get) if off else None)


def m_dist_shift(dim, planned, texts, ref):
    now, before = count(texts)[dim], count(ref)[dim]
    if not now or not before:
        return None, None
    terms = sorted(set(now) | set(before))
    p = np.array([now[t] for t in terms], float)
    q = np.array([before[t] for t in terms], float)
    p, q = p / p.sum(), q / q.sum()
    gain = dict(zip(terms, p - q))
    top = max(gain, key=gain.get)
    return float(jensenshannon(p, q, base=2)), (top if gain[top] > 0 else None)


RUN = {"ours": m_ours, "ours_no_sem": m_ours_no_sem, "exact": m_exact, "fuzzy": m_fuzzy,
       "dist_shift": m_dist_shift}


# ---------------------------------------------------------------- data

def real_pools(conn):
    """Real research-repo texts: {dim: {term: [text]}} for texts that mention exactly ONE term of that
    dimension, plus noise texts that mention no algorithm / metric / target at all."""
    pools = {"algorithm": defaultdict(list), "metric": defaultdict(list)}
    noise = []
    for team in research_team_ids(conn):
        rows = conn.execute("SELECT ts, text, source, meta FROM activities WHERE team_id = ? ORDER BY ts",
                            (team,)).fetchall()
        for text in texts_of(rows):
            found = mentions_of(text)
            if not any(found.values()):
                noise.append(text)
                continue
            for dim in pools:
                if len(found[dim]) == 1:
                    pools[dim][next(iter(found[dim]))].append(text)
    return {d: {t: v for t, v in p.items() if len(v) >= 3} for d, p in pools.items()}, noise


def mixed(rng, on, off, n, n_off, noise, n_noise):
    texts = [rng.choice(on) for _ in range(n - n_off)] + [rng.choice(off) for _ in range(n_off)]
    texts += rng.sample(noise, min(n_noise, len(noise)))
    rng.shuffle(texts)
    return texts


def build_real(rng, pools, noise):
    """E1. Scenario -> list of (n_mentions, current share, reference share)."""
    scenarios = {
        "on_plan": [(10, 0.0, 0.0), (10, 0.1, 0.0)],
        "gradual": [(10, s, 0.0) for s in (0.3, 0.5, 0.7, 1.0)],
        "off_from_start": [(10, s, s) for s in (0.5, 0.7, 1.0)],
        "sparse": [(3, s, 0.0) for s in (0.0, 1 / 3, 2 / 3, 1.0)],
    }
    windows = []
    for dim, pool in pools.items():
        plans = [t for t, v in pool.items() if len(v) >= MIN_POOL]
        for a in plans:
            for scenario, settings in scenarios.items():
                for n, share, ref_share in settings:
                    for _ in range(REPEATS):
                        b = rng.choice([t for t in pool if t != a])
                        n_off, n_ref_off = round(share * n), round(ref_share * 10)
                        windows.append({
                            "experiment": "E1_real_text", "scenario": scenario, "dimension": dim,
                            "planned": rng.choice(plan_ways(dim, a)), "plan_term": a,
                            "changed_to": b if n_off else "", "n_mentions": n,
                            "true_share": truth_of(n_off, n)[0], "true_severity": truth_of(n_off, n)[1],
                            "texts": mixed(rng, pool[a], pool[b], n, n_off, noise, rng.randint(5, 15)),
                            "ref": mixed(rng, pool[a], pool[b], 10, n_ref_off, noise, 5)})
    return windows


def build_unseen(rng, noise):
    """E2: planted drift written only with UNSEEN phrasings."""
    windows = []
    for dim, options in UNSEEN.items():
        for a, ways in options.items():
            for share in (0.0, 0.1, 0.3, 0.5, 0.7, 1.0):
                for _ in range(REPEATS):
                    b = rng.choice([t for t in options if t != a])
                    n_off = round(share * 10)
                    windows.append({
                        "experiment": "E2_unseen_phrasing", "scenario": "unseen", "dimension": dim,
                        "planned": rng.choice(plan_ways(dim, a)), "plan_term": a,
                        "changed_to": b if n_off else "", "n_mentions": 10,
                        "true_share": share, "true_severity": severity_of(share),
                        "texts": mixed(rng, ways, options[b], 10, n_off, noise, 8),
                        "ref": mixed(rng, ways, ways, 10, 0, noise, 5)})
    return windows


def build_hard_negatives(rng, noise):
    """E3: on-plan work + 1-3 texts that only compare with / remove another option. Truth: no drift."""
    windows = []
    for dim, options in CASES.items():
        if dim == "target":
            continue
        for a, (_, team_ways) in options.items():
            for n_cmp in (1, 2, 3):
                for _ in range(REPEATS):
                    b = rng.choice([t for t in options if t != a])
                    texts = [rng.choice(team_ways) for _ in range(10 - n_cmp)]
                    texts += [rng.choice(COMPARISON).format(a=display(dim, a), b=display(dim, b))
                              for _ in range(n_cmp)]
                    texts += rng.sample(noise, 8)
                    rng.shuffle(texts)
                    windows.append({
                        "experiment": "E3_hard_negative", "scenario": f"{n_cmp}_comparisons", "dimension": dim,
                        "planned": rng.choice(plan_ways(dim, a)), "plan_term": a, "changed_to": "",
                        "n_mentions": 10, "true_share": 0.0, "true_severity": "none",
                        "texts": texts, "ref": [rng.choice(team_ways) for _ in range(10)]})
    return windows


# ---------------------------------------------------------------- judging

def judge(windows):
    """Adds per-method predictions to each window."""
    for w in windows:
        for m in METHODS:
            score, named = RUN[m](w["dimension"], w["planned"], w["texts"], w["ref"])
            w[f"{m}_score"] = score
            w[f"{m}_severity"] = "no_evidence" if score is None else severity_of(score)
            w[f"{m}_named"] = named
    return windows


def is_drift(sev):
    return sev not in ("none", "no_evidence")


def metrics(rows, m):
    y = np.array([is_drift(r["true_severity"]) for r in rows])
    p = np.array([is_drift(r[f"{m}_severity"]) for r in rows])
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    fn, tn = int((y & ~p).sum()), int((~y & ~p).sum())
    graded = [r for r in rows if r[f"{m}_score"] is not None]
    found = [r for r in rows if is_drift(r["true_severity"]) and is_drift(r[f"{m}_severity"])]
    return {
        "windows": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": (tp + tn) / len(rows),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "fnr": fn / (fn + tp) if fn + tp else float("nan"),
        "severity_acc": np.mean([r[f"{m}_severity"] == r["true_severity"] for r in rows]),
        "severity_macro_f1": f1_score([r["true_severity"] for r in rows], [r[f"{m}_severity"] for r in rows],
                                      average="macro", zero_division=0),
        "score_mae": np.mean([abs(r[f"{m}_score"] - r["true_share"]) for r in graded]) if graded else float("nan"),
        "no_evidence": len(rows) - len(graded),
        "identification_acc": np.mean([r[f"{m}_named"] == r["changed_to"] for r in found]) if found else float("nan"),
    }


def bootstrap_f1_ci(rows, m, rng):
    """95% bootstrap interval of the drift yes/no F1 (windows resampled with replacement)."""
    y = np.array([is_drift(r["true_severity"]) for r in rows])
    p = np.array([is_drift(r[f"{m}_severity"]) for r in rows])
    idx = rng.integers(0, len(rows), (N_BOOT, len(rows)))
    yy, pp = y[idx], p[idx]
    tp, fp, fn = (yy & pp).sum(1), (~yy & pp).sum(1), (yy & ~pp).sum(1)
    denom = 2 * tp + fp + fn
    f1 = (2 * tp / np.where(denom, denom, 1))[denom > 0]
    return (np.percentile(f1, 2.5), np.percentile(f1, 97.5)) if len(f1) else (float("nan"),) * 2


def cause_of(r):
    """Why did OUR method get this window wrong? (rule-based first guess, check by hand)"""
    truth, pred = is_drift(r["true_severity"]), is_drift(r["ours_severity"])
    off = r["ours_named"]
    if truth and not pred:
        if r["ours_score"] is None:
            return "FN: no mention recognised (phrasing not covered by mentions.py)"
        if r["ours_score"] > 0:
            return "FN: drift under-counted (some off-plan mentions not recognised or below 0.20)"
        if r["changed_to"] and r["changed_to"] not in count(r["texts"])[r["dimension"]]:
            return f"FN: switch to '{r['changed_to']}' not recognised (phrasing missed or mapped to the plan's name)"
        return f"FN: '{r['changed_to']}' judged close in meaning to the plan (MiniLM >= MATCH_AT)"
    if pred and not truth:
        if r["experiment"] == "E3_hard_negative":
            return "FP: comparison / removal mention counted as use"
        if off and off == r["plan_term"]:
            return "FP: plan written differently from its short name and MiniLM did not match it"
        return f"FP: on-plan text recognised as '{off}' (phrasing mapped to the wrong name)"
    return "severity off by one level"


def timeline_runs(rng, pools, noise, n_runs=20, weeks=12, onset=6, per_week=6, span=3):
    """E4: weekly detector runs over a team that switches option at `onset`."""
    out = []
    for dim, pool in pools.items():
        plans = [t for t, v in pool.items() if len(v) >= MIN_POOL]
        for _ in range(n_runs):
            a = rng.choice(plans)
            b = rng.choice([t for t in pool if t != a])
            planned = rng.choice(plan_ways(dim, a))
            week_texts, week_off = [], []
            for wk in range(weeks):
                share = 0.0 if wk < onset else min(1.0, 0.25 * (wk - onset + 1))
                n_off = round(share * per_week)
                week_texts.append(mixed(rng, pool[a], pool[b], per_week, n_off, noise, 4))
                week_off.append(n_off)
            ref = [t for wk in range(span) for t in week_texts[wk]]
            for m in METHODS:
                flags = []
                for wk in range(span - 1, weeks):
                    texts = [t for k in range(wk - span + 1, wk + 1) for t in week_texts[k]]
                    score, _ = RUN[m](dim, planned, texts, ref)
                    flags.append((wk, score is not None and score >= DRIFT_AT))
                false_alarms = sum(f for wk, f in flags if wk < onset)
                first = next((wk for wk, f in flags if f and wk >= onset), None)
                out.append({"dimension": dim, "planned": planned, "changed_to": b, "method": m,
                            "weeks_before_switch": sum(1 for wk, _ in flags if wk < onset),
                            "false_alarm_weeks": false_alarms,
                            "detected": first is not None,
                            "delay_weeks": (first - onset) if first is not None else ""})
    return out


# ---------------------------------------------------------------- main

def fmt(v):
    return "  -  " if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def main():
    conn = connect()
    pools, noise = real_pools(conn)
    print(f"Real text pools: " + ", ".join(f"{d}: {len(p)} terms / {sum(map(len, p.values()))} texts"
                                          for d, p in pools.items()) + f", noise texts: {len(noise)}")

    windows, timelines = [], []
    for seed in SEEDS:
        rng = random.Random(seed)
        for w in build_real(rng, pools, noise) + build_unseen(rng, noise) + build_hard_negatives(rng, noise):
            w["seed"] = seed
            windows.append(w)
        timelines += [{**t, "seed": seed} for t in timeline_runs(rng, pools, noise)]
    print(f"Judging {len(windows)} windows x {len(METHODS)} methods ...")
    judge(windows)

    groups = defaultdict(list)
    for w in windows:
        groups[w["experiment"]].append(w)
        groups[f"{w['experiment']}/{w['scenario']}"].append(w)
    groups["ALL (E1+E2+E3)"] = windows

    np_rng = np.random.default_rng(0)
    summary = []
    print(f"\n{'group':<34} {'method':<12} {'n':>5} {'acc':>5} {'prec':>5} {'rec':>5} {'F1':>5} "
          f"{'FPR':>5} {'FNR':>5} {'sevAc':>5} {'sevF1':>5} {'ident':>5}  F1 95% CI")
    for name in sorted(groups, key=lambda g: (g.startswith("ALL"), g)):
        rows = groups[name]
        for m in METHODS:
            s = metrics(rows, m)
            lo, hi = bootstrap_f1_ci(rows, m, np_rng) if "/" not in name else (float("nan"),) * 2
            summary.append({"group": name, "method": m, **s, "f1_ci_low": lo, "f1_ci_high": hi})
            ci = f"[{lo:.2f}, {hi:.2f}]" if not np.isnan(lo) else ""
            print(f"{name:<34} {m:<12} {s['windows']:>5} {fmt(s['accuracy']):>5} {fmt(s['precision']):>5} "
                  f"{fmt(s['recall']):>5} {fmt(s['f1']):>5} {fmt(s['fpr']):>5} {fmt(s['fnr']):>5} "
                  f"{fmt(s['severity_acc']):>5} {fmt(s['severity_macro_f1']):>5} {fmt(s['identification_acc']):>5}  {ci}")
        print()

    print("E4 timeline (switch at week 6, detector on the last 3 weeks):")
    for m in METHODS:
        t = [r for r in timelines if r["method"] == m]
        weeks_before = sum(r["weeks_before_switch"] for r in t)
        alarms = sum(r["false_alarm_weeks"] for r in t)
        delays = [r["delay_weeks"] for r in t if r["detected"]]
        print(f"  {m:<12} detected {len(delays)}/{len(t)}   false-alarm weeks before switch "
              f"{alarms}/{weeks_before}   mean delay {np.mean(delays) if delays else float('nan'):.2f} weeks")

    errors = [w for w in windows if is_drift(w["true_severity"]) != is_drift(w["ours_severity"])]
    causes = Counter(re.sub(r"'[^']*'", "'..'", cause_of(w)) for w in errors)   # group by cause, not by term
    print(f"\nOur method: {len(errors)} drift yes/no errors out of {len(windows)} windows. Causes:")
    for c, n in causes.most_common():
        print(f"  {n:>5}  {c}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "drift_validation_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in summary)
    with open(RESULTS_DIR / "drift_validation_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "scenario", "seed", "dimension", "planned", "changed_to", "true_share",
                    "true_severity", "ours_score", "ours_severity", "ours_named", "likely_cause", "texts"])
        for e in errors:
            w.writerow([e["experiment"], e["scenario"], e["seed"], e["dimension"], e["planned"], e["changed_to"],
                        e["true_share"], e["true_severity"], e["ours_score"], e["ours_severity"], e["ours_named"],
                        cause_of(e), " || ".join(t[:200].replace("\n", " ") for t in e["texts"])])
    with open(RESULTS_DIR / "drift_validation_timeline.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(timelines[0]))
        w.writeheader()
        w.writerows(timelines)
    print(f"\nSaved summary, errors and timeline CSVs to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
