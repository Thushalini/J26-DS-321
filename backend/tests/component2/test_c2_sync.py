"""Live sync: only what changed is saved and classified again, and a sync that died does not block the team."""
import subprocess
from datetime import timedelta

import numpy as np
import pytest

from component2.collect.extract_repos import extract_commits, extract_stats
from component2.db import save_labels

TEAM = "live__t"


def row(n, text, member="M-1", source="code_change", **meta):
    return {"activity_id": f"code:{TEAM}:{n}", "team_id": TEAM, "source": source, "member_id": member,
            "ts": "2026-10-09T10:00:00Z", "text": text, "meta": {"file": f"{n}.py", "cell_type": "code", **meta}}


@pytest.fixture()
def labelled(conn, tmp_path, monkeypatch, fake_embed):
    """(sync, classified, use_model): `classified` collects every text sent to the encoder."""
    import joblib
    from sklearn.linear_model import LogisticRegression
    from buddy import sync
    from component2 import embedder
    from component2.classify.train_model import structure_row
    classified = []

    def embed(texts):
        classified.extend(texts)
        return fake_embed(texts)
    monkeypatch.setattr(embedder, "embed", embed)
    monkeypatch.setattr(sync, "MODEL_DIR", tmp_path)

    def use_model(classes):
        texts = ["fillna dropna", "accuracy score"]
        X = np.hstack([fake_embed(texts), [structure_row("code_change", "code", t) for t in texts]])
        joblib.dump(LogisticRegression().fit(X.astype(float), classes), tmp_path / "stage_classifier.joblib")
    use_model(["data_cleaning", "model_evaluation"])
    return sync, classified, use_model


def labels(conn, labeller="model"):
    return dict(conn.execute("SELECT activity_id, stage FROM stage_labels WHERE labeller = ?", (labeller,)).fetchall())


def test_only_new_and_changed_activities_are_classified_again(conn, labelled):
    sync, classified, _ = labelled
    sync.replace_repo_activities(conn, TEAM, [row(1, "one"), row(2, "two"), row(3, "three")])
    assert sync.label_team(conn, TEAM) and len(classified) == 3
    save_labels(conn, "gold", [(row(1, "")["activity_id"], "eda", None), (row(3, "")["activity_id"], "eda", None)])

    classified.clear()
    # 1 only changes owner, 2 changes text, 3 disappears, 4 is new
    sync.replace_repo_activities(conn, TEAM, [row(1, "one", member="M-2"), row(2, "TWO"), row(4, "four")])
    assert sync.label_team(conn, TEAM)
    assert [t.split("] ")[1] for t in classified] == ["TWO", "four"]
    saved = conn.execute("SELECT activity_id, member_id, text FROM activities ORDER BY activity_id").fetchall()
    assert [(m, t) for _, m, t in saved] == [("M-2", "one"), ("M-1", "TWO"), ("M-1", "four")]
    assert set(labels(conn)) == set(labels(conn, "baseline")) == {aid for aid, _, _ in saved}
    assert list(labels(conn, "gold")) == [row(1, "")["activity_id"]]           # a hand label is kept while its text is the same

    classified.clear()
    sync.replace_repo_activities(conn, TEAM, [row(1, "one", member="M-2"), row(2, "TWO"), row(4, "four")])
    assert sync.label_team(conn, TEAM) and classified == []


def test_the_result_is_the_same_as_classifying_everything(conn, labelled):
    sync, _, _ = labelled
    final = [row(1, "df.fillna(0)"), row(2, "accuracy score"), row(3, "text", source="notebook_cell")]
    sync.replace_repo_activities(conn, TEAM, [row(1, "old"), row(3, "text", source="notebook_cell", cell_type="markdown")])
    sync.label_team(conn, TEAM)
    sync.replace_repo_activities(conn, TEAM, final)
    sync.label_team(conn, TEAM)
    query = "SELECT activity_id, labeller, stage, confidence FROM stage_labels ORDER BY 1, 2"
    step_by_step = conn.execute(query).fetchall()
    for table in ("stage_labels", "label_versions", "activities"):
        conn.execute(f"DELETE FROM {table}")
    sync.replace_repo_activities(conn, TEAM, final)
    sync.label_team(conn, TEAM)
    assert conn.execute(query).fetchall() == step_by_step and len(step_by_step) == 6


def test_a_new_model_labels_everything_again(conn, labelled, tmp_path):
    sync, classified, use_model = labelled
    sync.replace_repo_activities(conn, TEAM, [row(1, "fillna dropna"), row(2, "accuracy score")])
    sync.label_team(conn, TEAM)
    assert set(labels(conn).values()) == {"data_cleaning", "model_evaluation"}
    classified.clear()
    use_model(["eda", "documentation"])
    sync.label_team(conn, TEAM)
    assert len(classified) == 2 and set(labels(conn).values()) == {"eda", "documentation"}
    (tmp_path / "stage_classifier.joblib").unlink()                            # no model: its old labels must not win
    assert sync.label_team(conn, TEAM) is False
    assert labels(conn) == {} and len(labels(conn, "baseline")) == 2


def test_chat_and_other_teams_are_left_alone(conn, labelled, add):
    sync, classified, _ = labelled
    add(TEAM, [("chat:1", "M-1", "chat", "2026-10-09T10:00:00Z", "hello", None)])
    add("live__other", [("o1", "M-9", "commit", "2026-10-09T10:00:00Z", "other", "eda")])
    sync.replace_repo_activities(conn, TEAM, [row(1, "one")])
    sync.label_team(conn, TEAM)
    sync.replace_repo_activities(conn, TEAM, [])
    assert [a for (a,) in conn.execute("SELECT activity_id FROM activities ORDER BY 1").fetchall()] == ["chat:1", "o1"]
    assert labels(conn).keys() == {"chat:1", "o1"} and not any("other" in t for t in classified)


# ---------- Reading the commits ----------

def test_commit_statistics_match_gitpython(tmp_path):
    import git

    def run(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=A", "-c", "user.email=a@t.io", *args],
                       check=True, capture_output=True)

    def commit(name, content, message):
        (tmp_path / name).write_bytes(content)
        run("add", "-A")
        run("commit", "-m", message)
    run("init", "-b", "main")
    commit("a.py", b"x = 1\ny = 2\n", "first")
    commit("two words é.py", b"z = 1\n", "odd name")
    commit("image.png", bytes(range(256)), "binary")
    run("checkout", "-b", "side")
    commit("b.py", b"b = 1\n", "side work")
    run("checkout", "main")
    commit("a.py", b"x = 1\n", "remove a line")
    run("mv", "a.py", "renamed.py")
    run("commit", "-m", "rename")
    run("merge", "--no-ff", "side", "-m", "Merge side")
    run("commit", "--allow-empty", "-m", "empty")

    with git.Repo(tmp_path) as repo:
        expected = {c.hexsha: (list(c.stats.files), c.stats.total["insertions"], c.stats.total["deletions"])
                    for c in repo.iter_commits()}
    assert len(expected) == 8 and extract_stats(tmp_path) == expected
    got = extract_commits(tmp_path)
    assert {c["sha"]: (c["files_changed"], c["insertions"], c["deletions"]) for c in got} == expected


# ---------- A sync that died ----------

def test_a_dead_sync_is_reported_and_can_be_started_again(conn, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from buddy import store, sync
    from buddy.router import router
    monkeypatch.setattr(store, "_ready", False)
    monkeypatch.setattr(sync, "run_sync", lambda team_id: None)
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    token = client.post("/app/auth/register", json={"email": "l@t.io", "name": "L", "password": "password123"}).json()["token"]
    me = {"Authorization": "Bearer " + token}
    team_id = client.post("/app/teams", json={"name": "Dead sync"}, headers=me).json()["team_id"]
    url = f"/app/teams/{team_id}/sync"

    def running_since(started):
        conn.execute("UPDATE teams SET sync_status = 'running', sync_message = 'Cloning', sync_started = ? WHERE team_id = ?",
                     (started, team_id))
        conn.commit()
    running_since(store.now(-timedelta(minutes=5)))
    assert client.get(url, headers=me).json()["status"] == "running"
    assert client.post(url, headers=me).status_code == 409
    for started in (store.now(-timedelta(minutes=31)), None):
        running_since(started)
        dead = client.get(url, headers=me).json()
        assert dead["status"] == "error" and "Sync now" in dead["message"]
        assert client.post(url, headers=me).json()["status"] == "running"
