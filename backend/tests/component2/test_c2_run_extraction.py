"""Part A step 2: saving what the extractors find, and the run over stored activities (throwaway database)."""
from component2.db import save_decisions
from component2.drift import run_extraction

TEAM = "demo__extract"


def put(add):
    add(TEAM, [
        ("n1", None, "notebook_cell", "2026-10-01T10:00:00Z",
         "from sklearn.ensemble import RandomForestClassifier\nm = RandomForestClassifier()\ny = df['Churn']", None),
        ("n2", None, "notebook_cell", "2026-10-02T10:00:00Z", "## Random forest results", None),
        ("c1", None, "code_change", "2026-10-03T10:00:00Z",
         "File: src/model.py\nclf = LogisticRegression()\ncross_val_score(clf, X, y, scoring='roc_auc')", None),
        ("c2", None, "code_change", "2026-10-04T10:00:00Z", "File: analysis.R\nrf <- randomForest(y ~ ., data)", None),
        ("c3", None, "code_change", "2026-10-05T10:00:00Z", "File: notes.py\nThe random forest was best", None),
        ("m1", None, "commit", "2026-10-06T10:00:00Z", "try xgboost", None),
    ], meta={"n1": {"cell_type": "code"}, "n2": {"cell_type": "markdown"},
             "c1": {"file": "src/model.py"}, "c2": {"file": "analysis.R"}, "c3": {"file": "notes.py"}})


def test_run_reads_python_with_ast_and_everything_else_as_planned(conn, add):
    put(add)
    results = run_extraction.run(conn)
    assert set(results) == {"n1", "n2", "c1", "c2", "c3"}                   # commits are not code
    assert results["n2"]["kind"] == "skip" and results["c2"]["kind"] == "r"
    assert results["c2"]["ast"] is None
    n1 = {(d.field, d.value) for d in results["n1"]["ast"].decisions}
    assert n1 == {("algorithm", "random forest"), ("target", "churn")}
    c1 = {(d.field, d.value) for d in results["c1"]["ast"].decisions}
    assert c1 == {("algorithm", "logistic regression"), ("metric", "roc auc")}      # header line "File: ..." is not code
    assert results["c3"]["ast"].status == "unparsed"                        # prose in a .py file: use the regex layer
    assert {d["value"] for d in results["c3"]["regex"]} == {"random forest"}


def test_rows_are_saved_and_replaced_on_a_rerun(conn, add):
    put(add)
    ast_rows, regex_rows = run_extraction.to_rows(run_extraction.run(conn))
    assert {r[0] for r in ast_rows} == {"n1", "c1", "c3"} and {r[0] for r in regex_rows} == {"n1", "c1", "c2", "c3"}
    save_decisions(conn, "ast", ast_rows)
    save_decisions(conn, "regex", regex_rows)
    rows = conn.execute("SELECT activity_id, dimension, value, confidence FROM decision_extractions "
                        "WHERE extractor = 'ast' ORDER BY activity_id, dimension, value").fetchall()
    assert ("n1", "algorithm", "random forest", 0.95) in rows and ("n1", "target", "churn", 0.85) in rows
    status = dict(conn.execute("SELECT activity_id, status FROM decision_runs WHERE extractor = 'ast'").fetchall())
    assert status == {"n1": "ok", "c1": "ok", "c3": "unparsed"}               # "ran, found nothing" is recorded too

    save_decisions(conn, "ast", [("n1", "ok", [{"field": "metric", "value": "accuracy"}])])      # a newer extractor
    rows = conn.execute("SELECT dimension, value FROM decision_extractions "
                        "WHERE extractor = 'ast' AND activity_id = 'n1'").fetchall()
    assert rows == [("metric", "accuracy")]                                  # old rows of that activity are gone
    assert conn.execute("SELECT COUNT(*) FROM decision_extractions WHERE extractor = 'regex'").fetchone()[0] > 0


def test_report_prints_without_a_database(conn, add, capsys):
    put(add)
    run_extraction.report(run_extraction.run(conn))
    out = capsys.readouterr().out
    assert "1 skipped" in out and "1 R" in out and "cascade" in out
