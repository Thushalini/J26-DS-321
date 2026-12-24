"""
Part A, step 2: human ground truth (a gold set) for the decision extractors, so they get a precision and recall
instead of only the coverage figures of run_extraction.py.

Two raters read code snippets WITHOUT seeing what any extractor found, and write down the target, algorithm(s)
and metric(s) the code actually uses (rules: docs/extractor_labelling_guide.md). Then the regex layer
(mentions.py), the AST layer (extract_ast.py) and the cascade (AST when the code parses, regex otherwise)
are scored against those labels.

  1. python -m component2.drift.extractor_gold make              [--size 400 --overlap 0.25]
       A STRATIFIED sample of the Python code activities. Sampling only where an extractor fired would
       overstate recall, so every case is in it:
         both        AST and regex both found something      (do they find the SAME thing?)
         regex_only  only the regex layer found something    (regex noise, or AST misses?)
         ast_only    only the AST layer found something
         neither     nothing found                           (what do BOTH miss?)
       Each item keeps its weight (activities in its stratum / items drawn from it), so the scores can be
       projected back to all activities. At most MAX_PER_TEAM items come from one repo.
       -> data/labelling/extractor_rater1.csv (every item), extractor_rater2.csv (the overlap share, for agreement),
          data/labelling/extractor_snippets/item_NNN.txt (the code, with line numbers),
          and the sample in table extraction_gold_items.
  2. Raters fill target / algorithm / metric (several values separated by ';', empty = none found) and put y in
     `done` when an item is finished.
  3. python -m component2.drift.extractor_gold load
       -> agreement on the overlap (exact match, and Cohen's Kappa on "value present" per decision);
          disagreements -> extractor_to_resolve.csv (fill `final`, 'none' for nothing, save it as
          extractor_resolved.csv, run load again). Labels go to table extraction_labels (rater1, rater2, gold).
  4. python -m component2.drift.extractor_gold score
       -> per decision and extractor: precision / recall / F1 weighted to the population, a 95% interval from a
          bootstrap over REPOS (items of one repo are not independent), the McNemar test AST vs regex (Holm
          corrected), recall with and without values outside the vocabulary, F1 per stratum
          -> data/results/extractor_gold_summary.csv, extractor_gold_errors.csv (every FP / FN, for the analysis).

The extractors are re-run on the gold items at scoring time, so an improved extractor is scored on the same
gold. Do not fix the extractor on these errors and then report the same numbers as a test result: label a
new sample (make with another --seed) for the final figures.
"""
import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from component2.config import LABEL_DIR
from component2.db import (connect, load_extraction_labels, save_extraction_labels, save_gold_items)
from component2.drift.evaluate_drift import RESULTS_DIR
from component2.drift.extract_ast import code_of_activity, extract_decisions
from component2.drift.mentions import ALGORITHMS, METRICS, find_mentions, normalise_target
from component2.drift.run_extraction import CODE_SOURCES, classify, regex_decisions
from component2.labelling.load_ratings import kappa_meaning, read_csv_any_encoding

FIELDS = ("target", "algorithm", "metric")
EXTRACTORS = ("regex", "ast", "cascade")
SAMPLE_SIZE = 400
OVERLAP = 0.25                  # share of items both raters label (the research plan asks for at least 20%)
SHARES = {"both": 0.35, "regex_only": 0.35, "ast_only": 0.10, "neither": 0.20}
MAX_PER_TEAM = 20
SEED = 42
BOOTSTRAP = 1000
SNIPPET_DIR_NAME = "extractor_snippets"
SHEET_FIELDS = ["item_no", "activity_id", "snippet_file", "target", "algorithm", "metric", "done", "notes"]
DONE = {"y", "yes", "x", "1", "done"}
NONE_WORDS = {"", "none", "-", "n/a", "na", "no", "nothing"}
OOV = "other:"                  # a value outside the extractors' vocabulary, e.g. other:adaboost


def path(name):
    return LABEL_DIR / name


# ---------- labels: what raters type -> comparable values ----------

def canonical(field, value):
    """'Random Forest', 'RF', 'XGBoost' -> mentions.py's short names; 'Sale Price' -> 'saleprice' (target);
    anything else -> 'other:<value>' so it is kept and reported, never silently dropped."""
    if field == "target":
        return normalise_target(value)
    low = value.strip().lower()
    vocabulary = ALGORITHMS if field == "algorithm" else METRICS
    if low in vocabulary:
        return low
    for text in (value, re.sub(r"\s+", "_", value.strip())):          # 'mean squared error' -> mean_squared_error
        found = find_mentions(text)[field]
        if len(found) == 1:
            return next(iter(found))
    return OOV + low


def parse_values(field, text):
    out = set()
    for part in re.split(r"[;,]", text or ""):
        if part.strip().lower() not in NONE_WORDS:
            out.add(canonical(field, part))
    return frozenset(out)


def show(values):
    return "; ".join(sorted(values)) if values else "none"


# ---------- 1. the sample ----------

def stratum(regex_found, ast_found):
    return {(True, True): "both", (True, False): "regex_only",
            (False, True): "ast_only", (False, False): "neither"}[(bool(regex_found), bool(ast_found))]


def predictions(source, text):
    """-> ({extractor: {field: frozenset}}, AST status) for one activity, exactly as run_extraction reads it."""
    code = code_of_activity(text) if source == "code_change" else text
    e = extract_decisions(code)
    regex = {f: frozenset() for f in FIELDS}
    for d in regex_decisions(code):
        regex[d["field"]] = regex[d["field"]] | {d["value"]}
    ast_ = {f: frozenset(c) for f, c in e.mentions().items()}
    return {"regex": regex, "ast": ast_, "cascade": regex if e.status == "unparsed" else ast_}, e.status


def candidates(conn):
    """Every Python code activity: [{"activity_id", "team_id", "stratum", "source", "text"}]."""
    pool = []
    for aid, team, source, text, meta in conn.execute(
            "SELECT activity_id, team_id, source, text, meta FROM activities WHERE source IN (?, ?) "
            "ORDER BY activity_id", CODE_SOURCES).fetchall():
        if classify(source, json.loads(meta or "{}")) != "python":
            continue
        pred, status = predictions(source, text)
        if status == "not_python":
            continue
        pool.append({"activity_id": aid, "team_id": team, "source": source, "text": text,
                     "stratum": stratum(any(pred["regex"].values()), any(pred["ast"].values()))})
    return pool


def quotas(available, size, shares):
    """Items per stratum: `shares` of `size`; a stratum with fewer items gives the rest to the others."""
    quota, open_ = {}, {s for s in shares if available.get(s)}
    left = min(size, sum(available.get(s, 0) for s in shares))
    while open_ and left > 0:
        total = sum(shares[s] for s in open_)
        want = {s: left * shares[s] / total for s in open_}
        full = {s for s in open_ if available[s] - quota.get(s, 0) <= want[s]}
        if not full:                                      # everyone has room: share out and stop
            ints = {s: int(want[s]) for s in open_}
            for s in sorted(open_, key=lambda s: want[s] - ints[s], reverse=True)[:left - sum(ints.values())]:
                ints[s] += 1
            for s in open_:
                quota[s] = quota.get(s, 0) + ints[s]
            break
        for s in full:                                    # small strata: take all, re-share the rest
            take = available[s] - quota.get(s, 0)
            quota[s] = available[s]
            left -= take
        open_ -= full
    return {s: quota.get(s, 0) for s in shares}


def draw(pool, size=SAMPLE_SIZE, shares=SHARES, per_team=MAX_PER_TEAM, seed=SEED):
    """Stratified sample, spread over repos (round robin, at most `per_team` per repo).
    -> items with "weight" = activities in the stratum / items drawn from it."""
    rng = random.Random(seed)
    by_stratum = defaultdict(list)
    for p in pool:
        by_stratum[p["stratum"]].append(p)
    want = quotas({s: len(v) for s, v in by_stratum.items()}, size, shares)
    per_repo, chosen = Counter(), []
    for s in sorted(shares, key=lambda s: len(by_stratum[s])):         # smallest stratum first
        by_team = defaultdict(list)
        for p in by_stratum[s]:
            by_team[p["team_id"]].append(p)
        teams = sorted(by_team)
        rng.shuffle(teams)
        for t in teams:
            rng.shuffle(by_team[t])
        picked = []
        while len(picked) < want[s]:
            progress = False
            for t in teams:
                if len(picked) < want[s] and by_team[t] and per_repo[t] < per_team:
                    picked.append(by_team[t].pop())
                    per_repo[t] += 1
                    progress = True
            if not progress:
                break                                     # every repo is used up or at its cap
        for p in picked:
            chosen.append({**p, "weight": round(len(by_stratum[s]) / len(picked), 4)})
    rng.shuffle(chosen)
    return chosen


def write_snippet(item):
    code = code_of_activity(item["text"]) if item["source"] == "code_change" else item["text"]
    file = item["text"].split("\n", 1)[0][6:] if item["source"] == "code_change" else "(notebook cell)"
    numbered = "\n".join(f"{n:>4} | {line}" for n, line in enumerate(code.split("\n"), start=1))
    (path(SNIPPET_DIR_NAME) / item["snippet_file"]).write_text(
        f"item {item['item_no']:03d}   source: {item['source']}   file: {file}\n"
        f"Judge ONLY this code (rules: backend/component2/docs/extractor_labelling_guide.md).\n\n{numbered}\n",
        encoding="utf-8")


def make(conn=None, size=SAMPLE_SIZE, overlap=OVERLAP, seed=SEED):
    conn = conn or connect()
    sheets = [path("extractor_rater1.csv"), path("extractor_rater2.csv")]
    if any(s.exists() for s in sheets):
        print("extractor_rater1.csv / extractor_rater2.csv already exist - not overwritten "
              "(delete both to draw a new sample; labels already loaded stay in the database until the next load).")
        return []
    pool = candidates(conn)
    items = draw(pool, size, seed=seed)
    n_overlap = max(1, round(len(items) * overlap)) if items else 0
    path(SNIPPET_DIR_NAME).mkdir(parents=True, exist_ok=True)
    for n, item in enumerate(items, start=1):
        item.update(item_no=n, snippet_file=f"item_{n:03d}.txt", overlap=n <= n_overlap)
        write_snippet(item)
    for sheet, rows in ((sheets[0], items), (sheets[1], [i for i in items if i["overlap"]])):
        with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
            w.writeheader()
            w.writerows({"item_no": i["item_no"], "activity_id": i["activity_id"], "snippet_file": i["snippet_file"],
                         **{k: "" for k in ("target", "algorithm", "metric", "done", "notes")}} for i in rows)
    save_gold_items(conn, items)
    population = Counter(p["stratum"] for p in pool)
    print(f"{len(pool)} Python code activities; sample of {len(items)} items "
          f"({n_overlap} also for rater 2), at most {MAX_PER_TEAM} per repo:")
    for s in SHARES:
        drawn = [i for i in items if i["stratum"] == s]
        print(f"  {s:<11} population {population[s]:>5}   drawn {len(drawn):>4}"
              + (f"   weight {drawn[0]['weight']}" if drawn else ""))
    print(f"-> {sheets[0]}\n-> {sheets[1]}\n-> {path(SNIPPET_DIR_NAME)}  (and table extraction_gold_items)")
    return items


# ---------- 3. agreement and gold ----------

def read_sheet(file):
    """{activity_id: {field: frozenset}} for the rows marked done."""
    out = {}
    if not file.exists():
        return out
    for row in read_csv_any_encoding(file):
        if (row.get("done") or "").strip().lower() in DONE:
            out[row["activity_id"]] = {f: parse_values(f, row.get(f)) for f in FIELDS}
    return out


def agreement(r1, r2):
    """Per field on the items both raters finished: exact agreement of the value SETS, and Cohen's Kappa on
    "value present" over every (item, value) pair either rater used for that field."""
    both = sorted(set(r1) & set(r2))
    out = {}
    for f in FIELDS:
        if not both:
            out[f] = {"items": 0, "exact": math.nan, "kappa": math.nan}
            continue
        space = sorted(set().union(*(r1[i][f] | r2[i][f] for i in both)))
        a = [v in r1[i][f] for i in both for v in space]
        b = [v in r2[i][f] for i in both for v in space]
        kappa = (1.0 if a == b else cohen_kappa_score(a, b)) if space and len(set(a) | set(b)) > 1 else math.nan
        out[f] = {"items": len(both), "exact": sum(r1[i][f] == r2[i][f] for i in both) / len(both), "kappa": kappa}
    return out


def read_resolved():
    """{(activity_id, field): frozenset} from extractor_resolved.csv (empty `final` = not resolved yet)."""
    out = {}
    if path("extractor_resolved.csv").exists():
        for row in read_csv_any_encoding(path("extractor_resolved.csv")):
            final = (row.get("final") or "").strip()
            if final and row.get("field") in FIELDS:
                out[(row["activity_id"], row["field"])] = parse_values(row["field"], final)
    return out


def build_gold(r1, r2, resolved):
    """-> (gold {activity_id: {field: set}}, still open [(activity_id, field, rater1 set, rater2 set)]).
    Items only rater 1 labelled take rater 1's labels; an item with an open field is left out until resolved."""
    gold, open_ = {}, []
    for aid, labels in r1.items():
        if aid not in r2:
            gold[aid] = dict(labels)
            continue
        g = {}
        for f in FIELDS:
            if labels[f] == r2[aid][f]:
                g[f] = labels[f]
            elif (aid, f) in resolved:
                g[f] = resolved[(aid, f)]
            else:
                open_.append((aid, f, labels[f], r2[aid][f]))
        if len(g) == len(FIELDS):
            gold[aid] = g
    return gold, open_


def load(conn=None):
    conn = conn or connect()
    r1, r2 = read_sheet(path("extractor_rater1.csv")), read_sheet(path("extractor_rater2.csv"))
    if not r1:
        print("No finished items in extractor_rater1.csv yet (put y in the `done` column).")
        return {}
    print(f"Finished items: rater 1 {len(r1)}, rater 2 {len(r2)}, both {len(set(r1) & set(r2))}")
    for f, a in agreement(r1, r2).items():
        if a["items"]:
            k = "n/a" if math.isnan(a["kappa"]) else f"{a['kappa']:.3f} ({kappa_meaning(a['kappa'])})"
            print(f"  {f:<10} exact agreement {a['exact']:.1%}   Kappa {k}")
    oov = Counter(v for r in (r1, r2) for labels in r.values() for f in ("algorithm", "metric")
                  for v in labels[f] if v.startswith(OOV))
    if oov:
        print(f"  outside the vocabulary (check for typos; real ones are kept as misses for BOTH extractors): "
              f"{dict(oov.most_common(10))}")

    gold, open_ = build_gold(r1, r2, read_resolved())
    item_no = dict(conn.execute("SELECT activity_id, item_no FROM extraction_gold_items").fetchall())
    if open_:
        with open(path("extractor_to_resolve.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["item_no", "activity_id", "snippet_file", "field", "rater1", "rater2", "final"])
            for aid, f, a, b in sorted(open_, key=lambda o: (item_no.get(o[0], 0), FIELDS.index(o[1]))):
                no = item_no.get(aid, 0)
                w.writerow([no, aid, f"item_{no:03d}.txt", f, show(a), show(b), ""])
        print(f"{len(open_)} disagreements -> {path('extractor_to_resolve.csv')} "
              f"(fill `final`, save as extractor_resolved.csv, run load again)")
    save_extraction_labels(conn, "rater1", r1)
    save_extraction_labels(conn, "rater2", r2)
    save_extraction_labels(conn, "gold", gold)
    print(f"Gold items: {len(gold)} ({sum(a in r2 for a in gold)} labelled by both raters) "
          f"-> table extraction_labels (rater1, rater2, gold)")
    return gold


# ---------- 4. scoring ----------

def gold_rows(conn):
    gold = load_extraction_labels(conn, "gold")
    rows = []
    for aid, no, team, s, weight, source, text in conn.execute(
            "SELECT g.activity_id, g.item_no, g.team_id, g.stratum, g.weight, a.source, a.text "
            "FROM extraction_gold_items g JOIN activities a ON a.activity_id = g.activity_id "
            "ORDER BY g.item_no").fetchall():
        if aid in gold and set(gold[aid]) == set(FIELDS):
            pred, status = predictions(source, text)
            rows.append({"activity_id": aid, "item_no": no, "team_id": team, "stratum": s, "weight": weight,
                         "status": status, "gold": gold[aid], "pred": pred})
    return rows


def pair_counts(row, ext, field, drop_oov=False):
    g, p = row["gold"][field], row["pred"][ext][field]
    if drop_oov:
        g = frozenset(v for v in g if not v.startswith(OOV))
    return len(g & p), len(p - g), len(g - p)


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else math.nan
    return precision, recall, f1


def totals(rows, ext, fields, weighted=True, drop_oov=False):
    tp = fp = fn = 0.0
    for r in rows:
        w = r["weight"] if weighted else 1.0
        for f in fields:
            a, b, c = pair_counts(r, ext, f, drop_oov)
            tp, fp, fn = tp + w * a, fp + w * b, fn + w * c
    return tp, fp, fn


def bootstrap_f1(rows, ext, fields, reps=BOOTSTRAP, seed=SEED):
    """95% interval of the weighted F1, resampling whole repos (their items are not independent)."""
    teams = sorted({r["team_id"] for r in rows})
    if len(teams) < 2:
        return math.nan, math.nan
    index = {t: n for n, t in enumerate(teams)}
    per_team = np.zeros((len(teams), 3))
    for r in rows:
        per_team[index[r["team_id"]]] += r["weight"] * np.array(
            [sum(pair_counts(r, ext, f)[k] for f in fields) for k in range(3)])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(teams), size=(reps, len(teams)))
    sums = np.stack([np.bincount(d, minlength=len(teams)) for d in draws]) @ per_team
    tp, fp, fn = sums[:, 0], sums[:, 1], sums[:, 2]
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.full(reps, np.nan), where=denominator > 0)
    f1 = f1[~np.isnan(f1)]
    return (float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))) if len(f1) else (math.nan, math.nan)


def mcnemar(rows, fields, a="ast", b="regex"):
    """Exact McNemar on items: is the extractor's value set exactly right (for every field in `fields`)?
    -> (a right & b wrong, b right & a wrong, p value). Unweighted: it tests the sample, not the population."""
    right = lambda r, e: all(r["pred"][e][f] == r["gold"][f] for f in fields)
    only_a = sum(right(r, a) and not right(r, b) for r in rows)
    only_b = sum(right(r, b) and not right(r, a) for r in rows)
    p = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def fmt(x):
    return "  -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}"


def score(conn=None):
    conn = conn or connect()
    rows = gold_rows(conn)
    if not rows:
        print("No gold items yet: run 'make', let the raters label, then 'load'.")
        return []
    teams = len({r["team_id"] for r in rows})
    print(f"{len(rows)} gold items from {teams} repos. Weighted = projected to every Python code activity "
          f"through the stratum weights; CI = 95% bootstrap over repos.\n")
    groups = [(f, (f,)) for f in FIELDS] + [("all", FIELDS)]
    summary = []
    print(f"  {'decision':<10}{'extractor':<10}{'P':>6}{'R':>6}{'F1':>6}   {'F1 95% CI':<13}"
          f"{'R in vocab':>11}   {'unweighted P / R / F1':<22}")
    for name, fields in groups:
        for ext in EXTRACTORS:
            p, r, f1 = prf(*totals(rows, ext, fields))
            lo, hi = bootstrap_f1(rows, ext, fields)
            _, r_in, _ = prf(*totals(rows, ext, fields, drop_oov=True))
            up, ur, uf = prf(*totals(rows, ext, fields, weighted=False))
            summary.append({"decision": name, "extractor": ext, "precision": p, "recall": r, "f1": f1,
                            "f1_ci_low": lo, "f1_ci_high": hi, "recall_in_vocabulary": r_in,
                            "unweighted_precision": up, "unweighted_recall": ur, "unweighted_f1": uf,
                            "items": len(rows), "repos": teams})
            print(f"  {name:<10}{ext:<10}{fmt(p):>6}{fmt(r):>6}{fmt(f1):>6}   [{fmt(lo)}, {fmt(hi)}]  "
                  f"{fmt(r_in):>10}   {fmt(up)} / {fmt(ur)} / {fmt(uf)}")
        print()

    tests = [(name, *mcnemar(rows, fields)) for name, fields in groups]
    adjusted = holm([t[3] for t in tests])
    print("McNemar, AST vs regex (item exactly right; Holm-corrected over the 4 tests):")
    for (name, only_ast, only_regex, p), p_adj in zip(tests, adjusted):
        print(f"  {name:<10} only AST right {only_ast:>4}   only regex right {only_regex:>4}   "
              f"p {p:.4f}   adjusted {p_adj:.4f}")
        for s in summary:
            if s["decision"] == name and s["extractor"] == "ast":
                s.update(mcnemar_only_ast_right=only_ast, mcnemar_only_regex_right=only_regex,
                         mcnemar_p=p, mcnemar_p_holm=p_adj)

    print("\nF1 (all decisions, unweighted) per stratum:")
    for s in SHARES:
        part = [r for r in rows if r["stratum"] == s]
        if part:
            print(f"  {s:<11} {len(part):>4} items   " + "   ".join(
                f"{ext} {fmt(prf(*totals(part, ext, FIELDS, weighted=False))[2])}" for ext in EXTRACTORS))
    oov = Counter(v for r in rows for f in FIELDS for v in r["gold"][f] if v.startswith(OOV))
    if oov:
        print(f"\nGold values outside the vocabulary (missed by every extractor): {dict(oov.most_common(10))}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "extractor_gold_summary.csv", "w", newline="", encoding="utf-8-sig") as fh:
        keys = list(dict.fromkeys(k for s in summary for k in s))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    errors = []
    for r in rows:
        for f in FIELDS:
            if any(r["pred"][e][f] != r["gold"][f] for e in EXTRACTORS):
                g = r["gold"][f]
                errors.append({"item_no": r["item_no"], "snippet_file": f"item_{r['item_no']:03d}.txt",
                               "activity_id": r["activity_id"], "team_id": r["team_id"], "stratum": r["stratum"],
                               "ast_status": r["status"], "field": f, "gold": show(g),
                               **{e: show(r["pred"][e][f]) for e in EXTRACTORS},
                               **{f"{e}_fp": show(r["pred"][e][f] - g) for e in ("ast", "regex")},
                               **{f"{e}_fn": show(g - r["pred"][e][f]) for e in ("ast", "regex")}})
    with open(RESULTS_DIR / "extractor_gold_errors.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(errors[0]) if errors else ["item_no"])
        w.writeheader()
        w.writerows(errors)
    print(f"\n-> {RESULTS_DIR / 'extractor_gold_summary.csv'}\n-> {RESULTS_DIR / 'extractor_gold_errors.csv'} "
          f"({len(errors)} item-decisions where at least one extractor is wrong)")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "load", "score"])
    ap.add_argument("--size", type=int, default=SAMPLE_SIZE)
    ap.add_argument("--overlap", type=float, default=OVERLAP)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.step == "make":
        make(size=args.size, overlap=args.overlap, seed=args.seed)
    else:
        {"load": load, "score": score}[args.step]()


if __name__ == "__main__":
    main()
