"""
Step 2e: Check the stage classifier on data it has never seen: the DASWOW dataset.

DASWOW (DAta Science WOrkflow) is a public set of 470 GitHub notebooks whose 9,678 code cells were
labelled by its authors with 10 workflow labels (Ramasamy, Sarasua, Bacchelli & Bernstein, EMSE 2023;
check the exact citation before quoting it). Using it answers two reviewer questions:
  - does our classifier, trained on 620 items from our own 45 repos, work on someone else's notebooks?
  - how does it compare with a model trained on DASWOW itself (the in-domain reference)?

The two label sets do not match one to one, so each DASWOW label lists the C2 stages that count as correct:

  DASWOW label          C2 stages that count as correct
  load_data             data_cleaning                      (coding guide: data ingestion = data cleaning)
  data_exploration      eda
  data_preprocessing    data_cleaning, feature_engineering (DASWOW does not split these two)
  modelling             model_development
  evaluation            model_evaluation
  prediction            model_development, model_evaluation
  result_visualization  eda, model_evaluation
  save_results          data_cleaning, deployment_mlops
  helper_functions      (left out: imports and function definitions, no clean C2 stage)
  comment_only          (left out: no code to classify)

Two scores:
  set accuracy   share of mapped cells whose predicted stage is in the allowed set
  coarse macro-F1  on 4 groups that map cleanly in both schemes:
                   PREP (load_data, data_preprocessing), EXPLORE (data_exploration),
                   MODEL (modelling), EVAL (evaluation)
The 95 % CI of the coarse macro-F1 resamples NOTEBOOKS, not cells, because cells of one notebook
are not independent.

Methods compared on exactly the same cells:
  keyword          the keyword baseline
  c2_model         our saved classifier (data/models/stage_classifier.joblib), used as it is
  daswow_trained   the same features and classifier trained on DASWOW, 5-fold GroupKFold by notebook
                   (no notebook in both training and test): the in-domain reference

Run from backend (after train_model):
    python -m component2.classify.evaluate_external
    python -m component2.classify.evaluate_external --csv path/to/f_DASWOW.csv
Outputs in data/results/: stage_external_daswow.csv (summary),
    stage_external_daswow_confusion.csv (DASWOW label x c2_model stage),
    stage_external_daswow_predictions.csv (every cell)
"""
import argparse
import ast
import csv
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from component2.classify.keyword_baseline import classify as keyword_classify
from component2.classify.train_model import MODEL_NAME, make_classifier, model_input, structure_row
from component2.config import DATA_DIR, MODEL_DIR
from component2.drift.evaluate_drift import RESULTS_DIR

DEFAULT_CSV = DATA_DIR / "external" / "daswow" / "f_DASWOW.csv"
SOURCE = "notebook_cell"          # every DASWOW item is a code cell
SEED = 42
BOOTSTRAP = 1000

ALLOWED = {
    "load_data": {"data_cleaning"},
    "data_exploration": {"eda"},
    "data_preprocessing": {"data_cleaning", "feature_engineering"},
    "modelling": {"model_development"},
    "evaluation": {"model_evaluation"},
    "prediction": {"model_development", "model_evaluation"},
    "result_visualization": {"eda", "model_evaluation"},
    "save_results": {"data_cleaning", "deployment_mlops"},
}
DASWOW_COARSE = {"load_data": "PREP", "data_preprocessing": "PREP", "data_exploration": "EXPLORE",
                 "modelling": "MODEL", "evaluation": "EVAL"}
C2_COARSE = {"data_cleaning": "PREP", "feature_engineering": "PREP", "eda": "EXPLORE",
             "model_development": "MODEL", "model_evaluation": "EVAL"}
COARSE = ["PREP", "EXPLORE", "MODEL", "EVAL"]


def cell_text(raw):
    """DASWOW stores a cell as the text of a Python list of lines: "['import pandas as pd', ...]"."""
    if not isinstance(raw, str):
        return ""
    try:
        lines = ast.literal_eval(raw)
        if isinstance(lines, list):
            return "\n".join(str(x) for x in lines)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    return raw


def load_daswow(path):
    df = pd.read_csv(path)
    df = pd.DataFrame({"notebook": df["filename"], "cell_number": df["cell_number"],
                       "label": df["primary_label"], "text": df["text"].map(cell_text)})
    df = df[df["label"].isin(ALLOWED) & (df["text"].str.strip() != "")].reset_index(drop=True)
    return df


def embeddings(texts):
    """MiniLM vectors for the DASWOW cells, cached so re-runs take seconds."""
    inputs = [model_input(SOURCE, t) for t in texts]
    cache = MODEL_DIR / "daswow_embeddings.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        if list(data["inputs"]) == inputs:
            print(f"Using cached embeddings for {len(inputs)} DASWOW cells")
            return data["vectors"]
    from sentence_transformers import SentenceTransformer
    print(f"Embedding {len(inputs)} DASWOW cells with {MODEL_NAME} (a few minutes the first time)...")
    vectors = SentenceTransformer(MODEL_NAME).encode(inputs, batch_size=64, show_progress_bar=True,
                                                     normalize_embeddings=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, inputs=np.array(inputs, dtype=object), vectors=vectors)
    return vectors


def set_accuracy(labels, preds):
    return float(np.mean([p in ALLOWED[l] for l, p in zip(labels, preds)]))


def coarse_f1(gold, pred):
    return f1_score(gold, pred, labels=COARSE, average="macro", zero_division=0)


def coarse_scores(df, preds):
    """Coarse macro-F1 with a 95 % CI from resampling notebooks."""
    mask = df["label"].isin(DASWOW_COARSE).to_numpy()
    gold = df.loc[mask, "label"].map(DASWOW_COARSE).to_numpy()
    pred = np.array([C2_COARSE.get(p, p) for p in np.asarray(preds)[mask]])
    groups = df.loc[mask, "notebook"].to_numpy()
    point = coarse_f1(gold, pred)

    rows_of = {}
    for n, g in enumerate(groups):
        rows_of.setdefault(g, []).append(n)
    books = list(rows_of)
    rng = np.random.default_rng(SEED)
    stats = []
    for _ in range(BOOTSTRAP):
        picked = rng.choice(len(books), size=len(books), replace=True)
        rows = np.concatenate([rows_of[books[i]] for i in picked])
        stats.append(coarse_f1(gold[rows], pred[rows]))
    low, high = np.percentile(stats, [2.5, 97.5])
    return point, low, high, int(mask.sum())


def daswow_trained_predictions(X, df):
    """In-domain reference: train on DASWOW, test on notebooks never seen in training.
    Trained on the coarse groups, then mapped back to one C2 stage per group."""
    mask = df["label"].isin(DASWOW_COARSE).to_numpy()
    y = df.loc[mask, "label"].map(DASWOW_COARSE).to_numpy()
    groups = df.loc[mask, "notebook"].to_numpy()
    Xm = X[mask]
    pred = np.empty(len(y), dtype=object)
    for train, test in GroupKFold(n_splits=5).split(Xm, y, groups):
        pred[test] = make_classifier().fit(Xm[train], y[train]).predict(Xm[test])
    back = {"PREP": "data_cleaning", "EXPLORE": "eda", "MODEL": "model_development", "EVAL": "model_evaluation"}
    out = np.full(len(df), None, dtype=object)
    out[mask] = [back[p] for p in pred]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="path to f_DASWOW.csv")
    args = parser.parse_args()

    df = load_daswow(args.csv)
    print(f"DASWOW: {len(df)} cells with a mapped label, {df['notebook'].nunique()} notebooks")
    print(dict(Counter(df["label"]).most_common()))

    model_file = MODEL_DIR / "stage_classifier.joblib"
    if not model_file.exists():
        print("No saved classifier - run python -m component2.classify.train_model first.")
        return

    vectors = embeddings(df["text"].tolist())
    extra = np.array([structure_row(SOURCE, "code", t) for t in df["text"]], dtype=float)
    X = np.hstack([vectors, extra])

    preds = {
        "keyword": np.array([keyword_classify(t, "code")[0] for t in df["text"]], dtype=object),
        "c2_model": joblib.load(model_file).predict(X).astype(object),
    }
    print("Training the in-domain reference (5 folds by notebook)...")
    preds["daswow_trained"] = daswow_trained_predictions(X, df)

    coarse_mask = df["label"].isin(DASWOW_COARSE).to_numpy()
    summary = []
    print(f"\n{'method':<16}{'set acc (all mapped)':>22}{'coarse macro-F1 [95% CI by notebook]':>40}")
    for name, p in preds.items():
        acc = set_accuracy(df["label"], p) if name != "daswow_trained" else None
        f1, low, high, n = coarse_scores(df, p)
        acc_text = f"{acc:.3f}" if acc is not None else "n/a"
        print(f"{name:<16}{acc_text:>22}{f'{f1:.3f} [{low:.3f}, {high:.3f}]':>40}   (n={n})")
        summary.append({"method": name, "set_accuracy": None if acc is None else round(acc, 4),
                        "coarse_macro_f1": round(f1, 4), "ci_low": round(low, 4), "ci_high": round(high, 4),
                        "coarse_cells": n, "mapped_cells": len(df), "notebooks": df["notebook"].nunique()})
    print("(daswow_trained only predicts the 4 coarse groups, so it has no set accuracy over all labels)")

    print("\nc2_model: per DASWOW label, share predicted in an allowed stage")
    for label in ALLOWED:
        m = (df["label"] == label).to_numpy()
        if m.any():
            print(f"  {label:<22}{set_accuracy(df.loc[m, 'label'], preds['c2_model'][m]):.3f}   ({m.sum()} cells)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(RESULTS_DIR / "stage_external_daswow.csv", index=False)
    pd.crosstab(df["label"], pd.Series(preds["c2_model"], name="c2_model")).to_csv(
        RESULTS_DIR / "stage_external_daswow_confusion.csv")
    out = df[["notebook", "cell_number", "label"]].copy()
    for name, p in preds.items():
        out[name] = p
    out["coarse_cell"] = coarse_mask
    out.to_csv(RESULTS_DIR / "stage_external_daswow_predictions.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
