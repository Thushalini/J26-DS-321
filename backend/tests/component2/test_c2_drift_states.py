"""The drift decision: followed / extended / replaced / no_evidence / no_plan (judge_decision).
MiniLM is replaced by fake_embed, so only the short names in mentions.py decide what is on plan."""
import json
import sqlite3

import pytest

from component2.api import contract, service
from component2.db import save_drift
from component2.drift import detect_drift
from component2.drift.detect_drift import REPLACED_AFTER, judge_decision, read_evidence

TEAM = "demo__states"
A = "M-aaaaaa"
RF, XGB, LR, SVM = "RandomForestClassifier()", "XGBClassifier()", "LogisticRegression()", "SVC()"


@pytest.fixture(autouse=True)
def no_model(monkeypatch, fake_embed):
    monkeypatch.setattr(detect_drift, "embed", fake_embed)


def day(n):
    return f"2026-10-{n:02d}T10:00:00Z"


def code(n, text, file="train.py"):
    return day(n), text, "code_change", json.dumps({"file": file, "commit": f"c{n}"})


def cell(n, text):
    return day(n), text, "notebook_cell", json.dumps({"notebook": "a.ipynb", "cell_type": "code"})


def message(n, text, files=(), n_files=None):
    return day(n), text, "commit", json.dumps({"files": list(files), "n_files": n_files or len(files)})


def judge(rows, planned="XGBoost", dim="algorithm"):
    return judge_decision(dim, planned, read_evidence(rows))


# ---------- The score goes up here, but the team did not leave its plan ----------

def test_extra_metrics_next_to_the_planned_one_are_not_drift():
    text = "print(accuracy_score(y, p), precision_score(y, p), recall_score(y, p), f1_score(y, p))"
    out = judge([code(n, text) for n in range(1, 6)], planned="F1", dim="metric")
    assert out["state"] == "extended" and out["departed_at"] is None


@pytest.mark.parametrize("order", [[XGB, LR, RF, SVM, XGB], [LR, RF, SVM, XGB, XGB], [LR, XGB, RF, SVM, XGB]])
def test_baselines_around_the_planned_model_are_not_drift(order):
    out = judge([code(n + 1, text) for n, text in enumerate(order)])
    assert out["state"] == "extended"


def test_baselines_added_later_in_other_files_are_not_drift():
    # the planned model's file was never touched again, so it is certainly still there
    rows = [code(1, XGB, "model.py"), code(2, LR, "lr.py"), code(3, RF, "rf.py"), code(4, SVM, "svm.py")]
    assert judge(rows)["state"] == "extended"


def test_the_planned_model_in_a_current_notebook_cell_is_still_used():
    assert judge([cell(1, XGB), cell(2, LR), cell(3, RF), cell(4, SVM)])["state"] == "extended"


# ---------- Real departures ----------

def test_never_used_planned_model_is_replaced():
    out = judge([code(n, RF) for n in range(1, 6)])
    assert out["state"] == "replaced"
    assert out["changed_to"] == "random forest" and out["departed_at"] == day(1)
    assert "never seen" in out["state_reason"]


def test_switch_in_the_middle_of_the_window_is_found_and_dated():
    out = judge([code(n, XGB) for n in range(1, 6)] + [code(n, RF) for n in range(6, 9)])
    assert out["state"] == "replaced" and out["departed_at"] == day(6)
    assert "last used on 2026-10-05" in out["state_reason"]


def test_going_back_to_the_plan_is_not_drift():
    rows = [code(1, XGB)] + [code(n, RF) for n in range(2, 6)] + [code(6, XGB)]
    assert judge(rows)["state"] == "extended"


def test_a_change_needs_enough_commits_before_it_counts():
    before = [code(1, XGB)]
    after = [code(n, RF) for n in range(2, 2 + REPLACED_AFTER)]
    almost = judge(before + after[:-1])
    assert almost["state"] == "extended" and "not in the latest 2 commits" in almost["state_reason"]
    assert judge(before + after)["state"] == "replaced"


def test_many_files_of_one_commit_are_one_step():
    out = judge([code(1, RF, f"f{i}.py") for i in range(6)])
    assert out["state"] == "no_evidence"       # one commit is too little


def test_a_commit_message_that_touches_the_file_ends_the_certainty():
    rows = [code(1, XGB, "model.py"), message(2, "clean up", ["model.py"])]
    assert judge(rows + [code(n, RF, "rf.py") for n in (3, 4, 5)])["state"] == "replaced"
    big = [code(1, XGB, "model.py"), message(2, "restructure", ["other.py"], n_files=80)]   # list was cut at 50
    assert judge(big + [code(n, RF, "rf.py") for n in (3, 4, 5)])["state"] == "replaced"


# ---------- Not enough to judge ----------

def test_followed_no_plan_and_no_evidence():
    assert judge([code(1, XGB)])["state"] == "followed"
    assert judge([code(1, XGB)], planned=None)["state"] == "no_plan"
    assert judge([code(1, "print('hi')")])["state"] == "no_evidence"


def test_chat_is_not_evidence_of_what_the_team_uses():
    chat = [(day(n), "maybe random forest?", "chat", "{}") for n in range(1, 8)]
    assert judge(chat)["state"] == "no_evidence"
    assert judge(chat + [code(9, XGB)])["state"] == "followed"


def test_a_plan_without_a_pattern_is_searched_for_literally():
    assert judge([code(1, "clf = TabNetClassifier(n_d=8)"), code(2, RF)], planned="TabNet Classifier")["state"] == "extended"
    # never seen under that name: it may be there under another one, so no drift is claimed
    unknown = judge([code(n, RF) for n in range(1, 6)], planned="TabNet")
    assert unknown["state"] == "no_evidence" and "cannot recognise" in unknown["state_reason"]


def test_a_target_that_was_never_found_is_not_called_replaced():
    # e.g. planned 'stage', coded as y = labels, while test files and demos contain y = df['churn']
    others = [code(n, "y = df['churn']") for n in range(3, 8)]
    out = judge(others, planned="stage", dim="target")
    assert out["state"] == "no_evidence" and out["departed_at"] is None and "cannot recognise" in out["state_reason"]
    # once it has been seen, its disappearance does count
    seen = judge([code(1, "y = df['stage']")] + others, planned="stage", dim="target")
    assert seen["state"] == "replaced" and seen["departed_at"] == day(3)


# ---------- Storage and output ----------

def test_departure_before_the_window_is_dated_from_the_whole_history(conn, add):
    rows = [("k1", A, "code_change", "2026-07-01T10:00:00Z", XGB, None),
            ("k2", A, "code_change", "2026-08-15T10:00:00Z", RF, None)]
    rows += [(f"k{n}", A, "code_change", day(n), RF, None) for n in (10, 11, 12)]
    add(TEAM, rows, meta={r[0]: {"file": "train.py", "commit": r[0]} for r in rows})
    save_drift(conn, detect_drift.detect_team(conn, TEAM, 30, planned={"algorithm": "XGBoost"}))
    algorithm = service.drift(conn, TEAM)["dimensions"][1]
    assert algorithm["state"] == "replaced" and algorithm["departed_at"] == "2026-08-15T10:00:00Z"
    assert "2026-07-01" in algorithm["state_reason"]
    assert contract.check_summary(service.team_summary(conn, TEAM)) == []


def test_the_state_sits_next_to_an_unchanged_score(conn, add):
    text = "print(accuracy_score(y, p), precision_score(y, p), recall_score(y, p), f1_score(y, p))"
    rows = [(f"k{n}", A, "code_change", day(n), text, None) for n in range(1, 6)]
    add(TEAM, rows, meta={r[0]: {"file": "train.py", "commit": r[0]} for r in rows})
    save_drift(conn, detect_drift.detect_team(conn, TEAM, 30, planned={"metric": "F1"}))
    out = service.drift(conn, TEAM)
    metric = out["dimensions"][2]
    assert (metric["drift_score"], metric["severity"]) == (0.75, "significant")       # what C3 and C4 read
    assert "75% of 20 mentions" in metric["explanation"]
    assert metric["state"] == "extended" and "still used" in metric["state_reason"]
    assert out["overall_severity"] == "significant" and out["overall_state"] == "extended"


def test_overall_state_includes_every_part(conn):
    def row(dim, score, severity, state):
        return {"team_id": TEAM, "window_end": day(1), "dimension": dim, "planned": "x", "seen_top": "y",
                "drift_score": score, "severity": severity, "explanation": "", "state": state}
    save_drift(conn, [row("P1::algorithm", 0.9, "significant", "extended"), row("P2::algorithm", 0.5, "moderate", "replaced")])
    out = service.drift(conn, TEAM)
    assert out["dimensions"][0]["part"] == "P1"             # C3 / C4: still the highest score
    assert out["overall_state"] == "replaced"               # P2 left its plan, although its score is lower


def test_contract_rejects_an_unknown_state(conn, add):
    add(TEAM, [("k1", A, "commit", day(1), "XGBoost", None)])
    save_drift(conn, detect_drift.detect_team(conn, TEAM, 30, planned={"algorithm": "XGBoost"}))
    summary = service.team_summary(conn, TEAM)
    summary["drift"]["dimensions"][1].update(state="drifting", departed_at="yesterday")
    assert len(contract.check_summary(summary)) == 2


OLD_TABLE = """CREATE TABLE drift_results (team_id TEXT NOT NULL, window_end TEXT NOT NULL, dimension TEXT NOT NULL,
    planned TEXT, seen_top TEXT, drift_score REAL, severity TEXT NOT NULL, explanation TEXT,
    PRIMARY KEY (team_id, window_end, dimension))"""


def test_a_database_from_before_1_4_is_read_and_then_upgraded(tmp_path, monkeypatch):
    import component2.config as c2config
    import component2.db as c2db
    if c2config.DATABASE_URL:
        pytest.skip("Refusing to run against a real database: DATABASE_URL is set.")
    path = tmp_path / "old.db"
    raw = sqlite3.connect(path)
    raw.execute(OLD_TABLE)
    raw.execute("INSERT INTO drift_results VALUES (?, ?, 'algorithm', 'xgboost', 'svm', 0.5, 'moderate', 'old')", (TEAM, day(1)))
    raw.commit()
    raw.close()
    monkeypatch.setattr(c2db, "DB_PATH", path)
    for create in (False, True, True):                       # not upgraded yet, upgraded, already upgraded
        c = c2db.connect(create_tables=create)
        row = service.drift(c, TEAM)["dimensions"][0]
        assert (row["drift_score"], row["state"], row["departed_at"]) == (0.5, None, None)
        assert service.drift(c, TEAM)["overall_state"] is None
        c.close()
