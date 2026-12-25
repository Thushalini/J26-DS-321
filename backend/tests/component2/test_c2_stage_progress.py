"""Stage progress: checklist tasks found in the repository or ticked by the team, per lifecycle stage."""
import json

import pytest

from component2.config import STAGES
from component2.progress.checklist import CHECKLIST, TASK_IDS
from component2.progress.stage_progress import build_progress, code_only

TS = "2026-10-09T10:00:00Z"


def code(text, file="clean.py", ts=TS):
    return ts, f"File: {file}\n{text}", "code_change", json.dumps({"file": file, "commit": "c1", "cell_type": "code"})


def commit(message, files=(), ts=TS):
    return ts, message + "\nFiles: " + ", ".join(files), "commit", json.dumps({"files": list(files)})


def stage(out, name):
    return next(s for s in out["stages"] if s["stage"] == name)


def task(out, task_id):
    return next(t for s in out["stages"] for t in s["tasks"] if t["id"] == task_id)


# ---------- The checklist ----------

def test_checklist_covers_the_seven_stages_with_unique_ids():
    assert list(CHECKLIST) == STAGES and all(CHECKLIST.values())
    assert len(TASK_IDS) == sum(len(tasks) for tasks in CHECKLIST.values()) == 33


# ---------- The percentage ----------

def test_one_of_five_cleaning_tasks_is_20_percent():
    out = build_progress([code("df = df.fillna(0)")])
    cleaning = stage(out, "data_cleaning")
    assert (cleaning["done"], cleaning["total"], cleaning["percent"]) == (1, 5, 20)
    found = task(out, "data_imputation")
    assert found["status"] == "done"
    assert found["evidence"] == {"found": "fillna", "file": "clean.py", "date": "2026-10-09", "kind": "code"}
    assert task(out, "noise_reduction")["status"] == "todo" and task(out, "noise_reduction")["evidence"] is None
    assert (out["overall"]["done"], out["overall"]["total"]) == (1, 33)


def test_the_first_evidence_is_the_one_shown():
    out = build_progress([code("x.dropna()", "a.py", "2026-09-01T00:00:00Z"), code("x.fillna(0)", "b.py")])
    assert task(out, "data_imputation")["evidence"]["file"] == "a.py"


def test_team_answers_win_and_not_applicable_leaves_the_total():
    rows = [code("df.fillna(0)")]
    out = build_progress(rows, marks={"data_imputation": "not_done", "noise_reduction": "done",
                                      "file_format": "not_applicable"})
    cleaning = stage(out, "data_cleaning")
    assert (cleaning["done"], cleaning["total"], cleaning["percent"]) == (1, 4, 25)
    assert task(out, "data_imputation")["status"] == "todo" and task(out, "data_imputation")["evidence"]
    everything = build_progress(rows, marks={t["id"]: "not_applicable" for t in CHECKLIST["eda"]})
    assert stage(everything, "eda")["percent"] is None                     # nothing applies: no percentage


# ---------- What does not count as evidence ----------

@pytest.mark.parametrize("text", ["# TODO: df.fillna(0)", "WORDS = ['fillna(', '.fillna(', 'dropna(']",
                                  '"""Use df.fillna(0) here."""', '"""long\ndf.fillna(0)\n"""'])
def test_comments_word_lists_and_docstrings_do_not_count(text):
    assert task(build_progress([code(text)]), "data_imputation")["status"] == "todo"


def test_code_around_quoted_text_still_counts():
    assert ".fillna(" in code_only("df['a # b'] = df['a'].fillna('none')  # fill")


def test_code_in_tests_and_ignored_files_does_not_count():
    rows = [code("df.fillna(0)", "tests/test_clean.py"), code("df.fillna(0)", "demo/words.py")]
    assert task(build_progress(rows, ignore=["demo"]), "data_imputation")["status"] == "todo"
    assert task(build_progress(rows), "data_imputation")["status"] == "done"
    assert task(build_progress(rows), "minimise_errors")["evidence"]["found"] == "tests/test_clean.py"    # having tests does


def test_markdown_cells_do_not_count():
    row = (TS, "We will call df.fillna(0)", "notebook_cell", json.dumps({"notebook": "a.ipynb", "cell_type": "markdown"}))
    assert task(build_progress([row]), "data_imputation")["status"] == "todo"


def test_commit_messages_file_names_and_plan_are_evidence():
    out = build_progress([commit("Handle missing values", ["requirements.txt", "Dockerfile"])], plan={"metric": "F1"})
    assert task(out, "data_imputation")["evidence"]["kind"] == "commit"
    assert task(out, "method_reproducibility")["evidence"]["found"] == "requirements.txt"
    assert task(out, "deployment_strategy")["status"] == "done"
    assert task(out, "quality_measures")["evidence"]["found"] == "metric: F1"
    assert not task(out, "user_acceptance")["visible_in_repo"]


@pytest.mark.parametrize("message", ["drop duplicate pypdf line", "Handle a missing drift score",
                                     "Add Predict screen with sample data", "Retrained models and results"])
def test_ordinary_software_commits_are_not_data_work(message):
    assert build_progress([commit(message)])["overall"]["done"] == 0


# ---------- The app's endpoints ----------

@pytest.fixture()
def app_client(conn, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from buddy import store
    from buddy.router import router
    monkeypatch.setattr(store, "_ready", False)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    def person(email):
        r = client.post("/app/auth/register", json={"email": email, "name": "P", "password": "password123"})
        return {"Authorization": "Bearer " + r.json()["token"]}
    return client, person


def test_team_can_tick_undo_and_see_progress(app_client, conn, add):
    client, person = app_client
    lead, stranger = person("lead@t.io"), person("other@t.io")
    team_id = client.post("/app/teams", json={"name": "Progress"}, headers=lead).json()["team_id"]
    url = f"/app/teams/{team_id}/behavior/progress"
    assert client.get(url, headers=lead).status_code == 404                   # nothing synced yet
    add(team_id, [("k1", None, "code_change", TS, "File: clean.py\ndf.fillna(0)", None)],
        meta={"k1": {"file": "clean.py", "cell_type": "code"}})

    first = client.get(url, headers=lead).json()
    assert first["editable"] and first["checklist"]["status"] == "draft" and stage(first, "data_cleaning")["percent"] == 20
    ticked = client.put(f"{url}/data_collection", json={"mark": "done"}, headers=lead).json()
    assert stage(ticked, "data_cleaning")["percent"] == 40 and task(ticked, "data_collection")["mark"] == "done"
    client.put(f"{url}/data_collection", json={"mark": "not_applicable"}, headers=lead)
    assert stage(client.get(url, headers=lead).json(), "data_cleaning")["percent"] == 25
    undone = client.put(f"{url}/data_collection", json={"mark": None}, headers=lead).json()
    assert stage(undone, "data_cleaning")["percent"] == 20

    assert client.put(f"{url}/made_up", json={"mark": "done"}, headers=lead).status_code == 404
    assert client.put(f"{url}/data_collection", json={"mark": "maybe"}, headers=lead).status_code == 422
    assert client.get(url, headers=stranger).status_code == 403
    assert client.put(f"{url}/data_collection", json={"mark": "done"}, headers=stranger).status_code == 403


@pytest.fixture()
def custom_team(app_client, add):
    """A synced team with a lead: (client, person, lead, team_id, progress url)."""
    client, person = app_client
    lead = person("lead@t.io")
    team_id = client.post("/app/teams", json={"name": "Custom"}, headers=lead).json()["team_id"]
    add(team_id, [("k1", None, "code_change", TS, "File: clean.py\ndf.fillna(0)", None)],
        meta={"k1": {"file": "clean.py", "cell_type": "code"}})
    return client, person, lead, team_id, f"/app/teams/{team_id}/behavior/progress"


def test_team_can_add_tick_rename_and_delete_its_own_task(custom_team):
    client, _, lead, _, url = custom_team
    before = client.get(url, headers=lead).json()
    r = client.post(f"{url}/custom-tasks", json={"stage": "data_cleaning", "label": "  Get  ethics approval "}, headers=lead)
    row = stage(r.json(), "data_cleaning")
    own = row["custom_tasks"][0]
    assert r.status_code == 200 and own["label"] == "Get ethics approval" and own["done"] is False
    assert row["custom"] == {"done": 0, "total": 1}

    one = f"{url}/custom-tasks/{own['id']}"
    ticked = client.put(one, json={"done": True}, headers=lead).json()
    row = stage(ticked, "data_cleaning")
    assert row["custom"] == {"done": 1, "total": 1} and ticked["overall"]["custom"] == {"done": 1, "total": 1}
    # the checklist's own numbers must not move
    assert [(s["done"], s["total"], s["percent"]) for s in ticked["stages"]] == \
           [(s["done"], s["total"], s["percent"]) for s in before["stages"]]
    assert ticked["overall"]["percent"] == before["overall"]["percent"] and len(ticked["stages"]) == 7

    renamed = stage(client.put(one, json={"label": "Ethics form"}, headers=lead).json(), "data_cleaning")
    assert renamed["custom_tasks"] == [{"id": own["id"], "label": "Ethics form", "done": True}]      # still ticked
    assert client.put(one, json={"label": "ethics FORM"}, headers=lead).status_code == 200         # its own name is no duplicate
    assert stage(client.delete(one, headers=lead).json(), "data_cleaning")["custom_tasks"] == []
    assert client.delete(one, headers=lead).status_code == 404


def test_custom_tasks_need_a_real_stage_and_a_new_short_name(custom_team):
    client, _, lead, _, url = custom_team

    def post(label, name="eda"):
        return client.post(f"{url}/custom-tasks", json={"stage": name, "label": label}, headers=lead)
    assert post("Plan the project", "planning").status_code == 400                                    # no new stages
    assert post("   ").status_code == 400 and post("x" * 81).status_code == 400
    assert post("explore the data and check its quality").status_code == 400                          # on the checklist
    assert [post(f"Task {i}").status_code for i in range(10)] == [200] * 10
    assert post("task 3").status_code == 400
    full = post("One more")
    assert full.status_code == 400 and "10" in full.json()["detail"]
    assert post("One more", "documentation").status_code == 200                                       # the limit is per stage


def test_only_the_team_can_change_its_tasks_and_examiners_do_not_see_the_names(custom_team, conn):
    client, person, lead, _, url = custom_team
    own = stage(client.post(f"{url}/custom-tasks", json={"stage": "eda", "label": "Ask Nimal about it"}, headers=lead).json(),
                "eda")["custom_tasks"][0]
    one = f"{url}/custom-tasks/{own['id']}"

    other = person("other@t.io")
    other_team = client.post("/app/teams", json={"name": "Other"}, headers=other).json()["team_id"]
    through_own_team = f"/app/teams/{other_team}/behavior/progress/custom-tasks/{own['id']}"
    for path, code_ in ((one, 403), (through_own_team, 404)):
        assert client.put(path, json={"done": True}, headers=other).status_code == code_
        assert client.delete(path, headers=other).status_code == code_
    assert client.post(f"{url}/custom-tasks", json={"stage": "eda", "label": "x"}, headers=other).status_code == 403

    examiner = person("viewer@t.io")
    conn.execute("UPDATE users SET role = 'examiner' WHERE email = 'viewer@t.io'")
    conn.commit()
    seen = client.get(url, headers=examiner)
    assert seen.status_code == 200 and "Nimal" not in seen.text
    assert stage(seen.json(), "eda")["custom_tasks"][0]["label"] == "Team task"
    assert client.put(one, json={"done": True}, headers=examiner).status_code == 403
    assert stage(client.get(url, headers=lead).json(), "eda")["custom_tasks"] == [own]                # nothing was changed


def test_file_names_are_hidden_for_research_teams(app_client, conn, add):
    client, person = app_client
    viewer = person("viewer@t.io")
    conn.execute("UPDATE users SET role = 'examiner' WHERE email = 'viewer@t.io'")
    add("demo__r", [("k1", None, "code_change", TS, "File: IT12345678.py\ndf.fillna(0)", None),
                    ("c1", None, "commit", TS, "x", None)],
        meta={"k1": {"file": "IT12345678.py", "cell_type": "code"}, "c1": {"files": ["docs/IT12345678.md"]}})
    from buddy import store
    store.sync_research_teams(conn) if hasattr(store, "sync_research_teams") else conn.execute(
        "INSERT INTO teams (team_id, name, is_research, created_at) VALUES ('demo__r', 'R', 1, ?)", (TS,))
    conn.commit()
    r = client.get("/app/teams/demo__r/behavior/progress", headers=viewer)
    assert r.status_code == 200 and "IT12345678" not in r.text and not r.json()["editable"]
    assert task(r.json(), "data_imputation")["evidence"]["found"] == "fillna"
    assert client.put("/app/teams/demo__r/behavior/progress/data_quality", json={"mark": "done"}, headers=viewer).status_code == 400


def test_the_summary_c4_reads_is_unchanged(conn, add):
    from component2.api import service
    add("demo__p", [("c1", "M-aaaaaa", "commit", TS, "clean data", "data_cleaning")])
    summary = service.team_summary(conn, "demo__p")
    assert summary["stage_breakdown"]["data_cleaning"] == 1.0 and "progress" not in summary
