"""Part A step 2: the extractor gold set (sample, rater sheets, agreement, gold, scoring)."""
import csv
import math

import pytest

from component2.db import load_extraction_labels
from component2.drift import extractor_gold as eg

F = frozenset


# ---------- what raters type ----------

@pytest.mark.parametrize("field, text, expected", [
    ("algorithm", "Random Forest; XGBoost", {"random forest", "xgboost"}),
    ("algorithm", "RF, svm", {"random forest", "svm"}),
    ("algorithm", "AdaBoost", {"other:adaboost"}),
    ("algorithm", "none", set()), ("algorithm", "", set()), ("algorithm", " - ", set()),
    ("metric", "f1; AUC; RMSE", {"f1-score", "roc auc", "rmse"}),
    ("metric", "mean squared error", {"mse"}),
    ("metric", "MAPE", {"other:mape"}),
    ("target", "Sale Price", {"saleprice"}),
])
def test_rater_text_becomes_comparable_values(field, text, expected):
    assert eg.parse_values(field, text) == expected


# ---------- the sample ----------

def pool(sizes, teams=10):
    """sizes: {stratum: n}; items spread over `teams` repos."""
    return [{"activity_id": f"{s}-{n}", "team_id": f"t{n % teams}", "stratum": s, "source": "notebook_cell",
             "text": "x = 1"} for s, k in sizes.items() for n in range(k)]


def test_quotas_follow_the_shares_and_move_spare_room():
    shares = eg.SHARES
    q = eg.quotas({"both": 1000, "regex_only": 1000, "ast_only": 1000, "neither": 1000}, 100, shares)
    assert q == {"both": 35, "regex_only": 35, "ast_only": 10, "neither": 20}
    q = eg.quotas({"both": 1000, "regex_only": 1000, "ast_only": 3, "neither": 1000}, 100, shares)
    assert q["ast_only"] == 3 and sum(q.values()) == 100                   # the 7 missing go to the others
    assert eg.quotas({"both": 5, "regex_only": 2}, 100, shares) == {"both": 5, "regex_only": 2, "ast_only": 0, "neither": 0}


def test_draw_is_stratified_weighted_capped_and_reproducible():
    p = pool({"both": 300, "regex_only": 600, "ast_only": 20, "neither": 3000})
    items = eg.draw(p, size=100)
    by = {s: [i for i in items if i["stratum"] == s] for s in eg.SHARES}
    assert {s: len(v) for s, v in by.items()} == {"both": 35, "regex_only": 35, "ast_only": 10, "neither": 20}
    assert by["neither"][0]["weight"] == 150.0 and by["ast_only"][0]["weight"] == 2.0     # population / drawn
    assert len({i["activity_id"] for i in items}) == 100
    assert [i["activity_id"] for i in eg.draw(p, size=100)] == [i["activity_id"] for i in items]
    assert [i["activity_id"] for i in eg.draw(p, size=100, seed=7)] != [i["activity_id"] for i in items]


def test_one_repo_cannot_fill_the_sample():
    p = pool({"both": 500}, teams=1) + [{**x, "team_id": "other"} for x in pool({"both": 50}, teams=1)]
    for n, x in enumerate(p):
        x["activity_id"] = f"a{n}"
    items = eg.draw(p, size=100, per_team=20)
    assert len(items) == 40 and max(sum(i["team_id"] == t for i in items) for t in ("t0", "other")) == 20


# ---------- agreement and gold ----------

R1 = {"a": {"target": F({"churn"}), "algorithm": F({"svm"}), "metric": F()},
      "b": {"target": F(), "algorithm": F({"xgboost"}), "metric": F({"f1-score"})},
      "c": {"target": F(), "algorithm": F(), "metric": F({"accuracy"})}}
R2 = {"a": {"target": F({"churn"}), "algorithm": F({"svm"}), "metric": F()},
      "b": {"target": F(), "algorithm": F({"xgboost", "svm"}), "metric": F({"f1-score"})}}


def test_agreement_on_the_items_both_raters_finished():
    a = eg.agreement(R1, R2)
    assert a["target"]["items"] == 2 and a["target"]["exact"] == 1.0 and a["target"]["kappa"] == 1.0
    assert a["algorithm"]["exact"] == 0.5
    assert 0 < a["algorithm"]["kappa"] < 1                                 # pairs: (a,svm) (a,xgb) (b,svm) (b,xgb)
    assert math.isnan(a["metric"]["kappa"]) is False
    assert eg.agreement(R1, {})["target"]["items"] == 0


def test_gold_takes_agreement_resolution_or_rater_one():
    gold, open_ = eg.build_gold(R1, R2, {})
    assert set(gold) == {"a", "c"}                                         # b waits: algorithm disagrees
    assert open_ == [("b", "algorithm", F({"xgboost"}), F({"xgboost", "svm"}))]
    gold, open_ = eg.build_gold(R1, R2, {("b", "algorithm"): F({"xgboost"})})
    assert gold["b"]["algorithm"] == {"xgboost"} and not open_


# ---------- scoring maths ----------

def row(team, weight, gold, regex, ast_, stratum="both"):
    pred = {"regex": regex, "ast": ast_, "cascade": ast_}
    empty = {f: F() for f in eg.FIELDS}
    return {"team_id": team, "weight": weight, "stratum": stratum, "gold": {**empty, **gold},
            "pred": {e: {**empty, **p} for e, p in pred.items()}}


def test_weighted_precision_recall_f1():
    rows = [row("t1", 1, {"algorithm": F({"svm"})}, {"algorithm": F({"svm", "knn"})}, {"algorithm": F({"svm"})}),
            row("t2", 3, {"algorithm": F({"xgboost"})}, {"algorithm": F()}, {"algorithm": F({"xgboost"})})]
    assert eg.totals(rows, "regex", ("algorithm",)) == (1, 1, 3)           # tp 1, fp 1 (knn), fn 3 (weight 3)
    assert eg.totals(rows, "regex", ("algorithm",), weighted=False) == (1, 1, 1)
    p, r, f1 = eg.prf(*eg.totals(rows, "ast", ("algorithm",)))
    assert (p, r, f1) == (1.0, 1.0, 1.0)
    assert all(math.isnan(x) for x in eg.prf(0, 0, 0))


def test_out_of_vocabulary_gold_is_a_miss_unless_dropped():
    rows = [row("t1", 1, {"algorithm": F({"svm", "other:adaboost"})}, {}, {"algorithm": F({"svm"})})]
    assert eg.prf(*eg.totals(rows, "ast", ("algorithm",)))[1] == 0.5
    assert eg.prf(*eg.totals(rows, "ast", ("algorithm",), drop_oov=True))[1] == 1.0


def test_bootstrap_interval_and_mcnemar():
    good = [row(f"t{n}", 1, {"metric": F({"f1-score"})}, {"metric": F({"f1-score", "mse"})},
                {"metric": F({"f1-score"})}) for n in range(30)]
    lo, hi = eg.bootstrap_f1(good, "ast", ("metric",))
    assert lo == hi == 1.0
    lo, hi = eg.bootstrap_f1(good, "regex", ("metric",))
    assert lo <= 2 / 3 <= hi
    only_ast, only_regex, p = eg.mcnemar(good, ("metric",))
    assert (only_ast, only_regex) == (30, 0) and p < 0.001
    assert eg.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


# ---------- end to end on a throwaway database ----------

@pytest.fixture()
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(eg, "LABEL_DIR", tmp_path / "labelling")
    monkeypatch.setattr(eg, "RESULTS_DIR", tmp_path / "results")
    (tmp_path / "labelling").mkdir()
    return tmp_path


CODE = {
    "n1": "from sklearn.ensemble import RandomForestClassifier\nm = RandomForestClassifier()\ny = df['Churn']",
    "n2": "# random forest is next\nprint('xgboost')",
    "n3": "from sklearn.metrics import classification_report\nprint(classification_report(y, p))",
    "n4": "x = df.describe()",
    "n5": "from sklearn.metrics import f1_score\ns = f1_score(y, p)",
    "n6": "plt.plot(h['loss'], label='Val Loss')",
}
TRUTH = {"n1": ("Churn", "random forest", ""), "n2": ("", "", ""), "n3": ("", "", "accuracy; precision; recall; f1"),
         "n4": ("", "", ""), "n5": ("", "", "f1"), "n6": ("", "", "")}


def fill(sheet, truth, change=None):
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    for r in rows:
        r["target"], r["algorithm"], r["metric"] = (change or {}).get(r["activity_id"], truth[r["activity_id"]])
        r["done"] = "y"
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=eg.SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)


def test_make_load_score(conn, add, files, capsys):
    add("demo__gold", [(aid, None, "notebook_cell", f"2026-10-0{n + 1}T10:00:00Z", code, None)
                       for n, (aid, code) in enumerate(CODE.items())],
        meta={aid: {"cell_type": "code"} for aid in CODE})
    items = eg.make(conn, size=6, overlap=0.5)
    assert len(items) == 6 and sum(i["overlap"] for i in items) == 3
    assert {i["stratum"] for i in items} >= {"both", "regex_only", "neither"}
    snippet = (files / "labelling" / "extractor_snippets" / "item_001.txt").read_text(encoding="utf-8")
    assert "   1 | " in snippet and "regex" not in snippet.split("\n", 2)[1]         # no extractor output shown
    assert conn.execute("SELECT COUNT(*) FROM extraction_gold_items").fetchone()[0] == 6
    assert eg.make(conn, size=6) == []                                      # sheets exist: not overwritten

    fill(files / "labelling" / "extractor_rater1.csv", TRUTH)
    overlap = [i["activity_id"] for i in items if i["overlap"]]
    fill(files / "labelling" / "extractor_rater2.csv", TRUTH, change={overlap[0]: ("", "svm", "")})
    gold = eg.load(conn)
    assert len(gold) == 5                                                   # one waits for resolution
    resolve = list(csv.DictReader(open(files / "labelling" / "extractor_to_resolve.csv", encoding="utf-8-sig")))
    assert len(resolve) >= 1 and resolve[0]["activity_id"] == overlap[0]
    for r in resolve:
        r["final"] = "; ".join(TRUTH[r["activity_id"]][eg.FIELDS.index(r["field"])].split(";")) or "none"
    with open(files / "labelling" / "extractor_resolved.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(resolve[0]))
        w.writeheader()
        w.writerows(resolve)
    gold = eg.load(conn)
    assert len(gold) == 6 and load_extraction_labels(conn, "gold") == gold
    assert set(load_extraction_labels(conn, "rater2")) == set(overlap)

    summary = eg.score(conn)
    out = capsys.readouterr().out
    assert "McNemar" in out and (files / "results" / "extractor_gold_errors.csv").exists()
    by = {(s["decision"], s["extractor"]): s for s in summary}
    assert by[("algorithm", "ast")]["precision"] == 1.0                     # the comment and the print are not models
    assert by[("algorithm", "regex")]["precision"] < 1.0
    assert by[("metric", "ast")]["recall"] < 1.0                            # classification_report: a known AST miss
    errors = list(csv.DictReader(open(files / "results" / "extractor_gold_errors.csv", encoding="utf-8-sig")))
    assert any(e["field"] == "metric" and "accuracy" in e["ast_fn"] for e in errors)
