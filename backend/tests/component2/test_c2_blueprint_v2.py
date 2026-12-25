"""Blueprint v2 (Part A step 1): the extra plan fields, approved versions (pivots) and the plan in force at a time.
Nothing here needs a database or a model."""
import json

import pytest

from component2.api import blueprint as bp
from component2.api import contract

FULL = {
    "target": "churned", "algorithms": ["LogisticRegression", "XGBoost"], "metric": "f1_macro",
    "problem_type": "Binary Classification", "validation": "stratified_5fold + 20% holdout",
    "datasets": ["telco_churn.csv"], "components": ["Cleaning", "EDA", "model"],
    "start": "2026-10-01", "milestones": {"eda_done": 4, "model_v1": "week 8", "report": "2026-12-01"},
    "versions": [
        {"effective_from": "2026-11-20", "reason": "class imbalance", "metric": "roc auc"},
        {"effective_from": "2026-11-05", "algorithms": ["LogisticRegression", "XGBoost", "Random Forest"]},
    ],
}


def test_contract_version_and_v1_output_unchanged():
    assert contract.CONTRACT_VERSION == "1.4"
    v2 = bp.clean_blueprint_v2(FULL)
    v1 = contract.clean_blueprint(FULL)
    assert {k: v2[k] for k in ("plan", "parts", "ignore")} == v1       # v1 part is exactly what it was
    assert contract.clean_blueprint({"target": "churn"}) == \
        {"plan": {"target": "churn", "algorithm": None, "metric": None}, "parts": [], "ignore": []}


def test_full_blueprint_is_cleaned():
    spec = bp.clean_spec(FULL)
    assert spec["problem_type"] == "binary_classification"
    assert spec["algorithms"] == ["LogisticRegression", "XGBoost"]
    assert spec["validation"] == {"text": "stratified_5fold + 20% holdout", "folds": 5, "holdout": 0.2, "stratified": True}
    assert spec["components"] == ["cleaning", "eda", "model"]
    assert spec["start"] == "2026-10-01T00:00:00Z"
    assert spec["milestones"]["eda_done"] == {"week": 4, "due": "2026-10-29T00:00:00Z"}      # end of week 4
    assert spec["milestones"]["model_v1"]["week"] == 8
    assert spec["milestones"]["report"] == {"week": None, "due": "2026-12-01T00:00:00Z"}
    assert [v["effective_from"] for v in spec["versions"]] == ["2026-11-05T00:00:00Z", "2026-11-20T00:00:00Z"]


def test_empty_and_garbage_input_gives_the_full_shape():
    for raw in (None, {}, "x", 5, []):
        spec = bp.clean_spec(raw)
        assert spec["algorithms"] == [] and spec["versions"] == [] and spec["milestones"] == {}
        assert spec["target"] is None and spec["validation"] is None and spec["start"] is None


def test_single_algorithm_and_c1_shapes_still_work():
    assert bp.clean_spec({"algorithm": "Random Forest"})["algorithms"] == ["Random Forest"]
    c1 = {"fields": {"target_variable": {"value": "churn", "status": "known"},
                     "algorithm": {"value": "XGBoost", "status": "confirmed"},
                     "evaluation_metric": {"value": "F1", "status": "uncertain"}}}
    spec = bp.clean_spec(c1)
    assert (spec["target"], spec["algorithms"], spec["metric"]) == ("churn", ["XGBoost"], None)


def test_invalid_parts_are_dropped_and_explained():
    problems = []
    spec = bp.clean_spec({"problem_type": "magic", "validation": 7, "metric": 5, "datasets": ["a.csv", "", "A.csv", 3],
                          "start": "soon", "milestones": {"x": "later", "": 3, "ok": 2},
                          "versions": [{"reason": "no date", "metric": "f1"},
                                       {"effective_from": "2026-11-01"},
                                       "junk"]}, problems)
    assert spec["problem_type"] is None and spec["validation"] is None and spec["metric"] is None
    assert spec["datasets"] == ["a.csv"]                              # blank, number and case-duplicate dropped
    assert spec["start"] is None and spec["versions"] == []
    assert spec["milestones"] == {"ok": {"week": 2, "due": None}}      # no start -> no date
    text = "\n".join(problems)
    for expected in ("problem_type", "validation", "metric", "datasets", "start", "milestones",
                     "versions[0].effective_from", "versions[1]", "versions[2].effective_from"):
        assert expected in text
    assert bp.check_blueprint({"target": "churn"}) == []
    assert bp.check_blueprint({"problem_type": "magic"})


@pytest.mark.parametrize("raw, folds, holdout", [
    ("5-fold CV", 5, None), ("10 fold", 10, None), ("20% holdout", None, 0.2), ("0.3 holdout", None, None),
    ({"folds": 5, "holdout": 20}, 5, 0.2), ({"holdout": 150}, None, None), ({"holdout": 1}, None, None), ({"folds": 1}, None, None),
    ({"folds": True}, None, None)])
def test_validation_parsing(raw, folds, holdout):
    result = bp.clean_validation(raw)
    got = (result or {}).get("folds"), (result or {}).get("holdout")
    assert got == (folds, holdout)


def test_plan_at_applies_versions_in_time_order():
    blueprint = bp.clean_blueprint_v2(FULL)
    before = bp.plan_at(blueprint, "2026-10-15T09:00:00Z")
    assert before["version"] == 0 and before["since"] is None
    assert before["metric"] == "f1_macro" and before["algorithm"] == "LogisticRegression"
    middle = bp.plan_at(blueprint, "2026-11-05T00:00:00Z")                # a version applies from its exact time
    assert middle["version"] == 1 and middle["algorithms"][-1] == "Random Forest" and middle["metric"] == "f1_macro"
    after = bp.plan_at(blueprint, "2026-12-30")
    assert after["version"] == 2 and after["metric"] == "roc auc" and after["since"] == "2026-11-20T00:00:00Z"
    assert after["algorithms"] == middle["algorithms"] and after["target"] == "churned"   # earlier change is kept
    with pytest.raises(ValueError):
        bp.plan_at(blueprint, "not a date")


def test_pivots_list_only_real_changes():
    raw = {"metric": "f1", "algorithms": ["xgboost"],
           "versions": [{"effective_from": "2026-11-01", "metric": "f1", "reason": "same value"},   # no change
                        {"effective_from": "2026-11-10", "metric": "roc auc", "reason": "imbalance"}]}
    result = bp.pivots(bp.clean_blueprint_v2(raw))
    assert result == [{"version": 2, "effective_from": "2026-11-10T00:00:00Z", "reason": "imbalance",
                       "changes": [{"field": "metric", "from": "f1", "to": "roc auc"}]}]


def test_a_blueprint_file_round_trips_through_json():
    cleaned = bp.clean_blueprint_v2(FULL)
    assert json.loads(json.dumps(cleaned)) == cleaned                   # plain data only: safe to store and send
    assert bp.clean_spec(cleaned["spec"]) == cleaned["spec"]            # cleaning twice changes nothing
