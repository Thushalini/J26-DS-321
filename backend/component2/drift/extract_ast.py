"""
Part A, step 2a: the static (AST) layer that finds what a piece of code DECIDES: target, algorithm, metric.

mentions.py (the regex layer) finds WORDS: "random forest" in a comment counts like a trained model.
This layer reads the code's syntax tree, so it only counts what the code does:

    from sklearn.ensemble import RandomForestClassifier as RF
    clf = RF(n_estimators=300)                    -> algorithm  random forest   (import alias resolved)
    cross_val_score(clf, X, y, scoring='f1_macro')-> metric     f1-score        (scoring= argument)
    rmse = np.sqrt(mean_squared_error(a, b))      -> metric     rmse            (not mse: regex FP cause)
    y = df['Churn']                               -> target     churn

    ALGORITHMS = {"xgboost": [...]}               -> nothing (a keyword list is not a model; regex counted it)

Names are the SAME short names mentions.py uses ("random forest", "f1-score", "roc auc", ...), so
the output plugs into count_mentions / detect_drift and the two layers can be compared directly.

Code from the database is often not a whole file: a commit's `code_change` holds only the lines it ADDED,
and notebook cells can hold %magics. So parsing is tolerant, in three tries:
    ok         the whole text parses
    repaired   it parses after up to MAX_REPAIRS broken lines were blanked
    partial    only some logical lines parse on their own (a call split over several lines is joined first)
    unparsed   nothing parses -> the caller falls back to the regex layer (the cascade)
    not_python a %%bash / %%sql style cell: nothing to extract, and no fallback either
Each decision has a confidence: 0.95 import resolved, 0.85 conventional alias (np, tf, nn) assumed,
0.7 name seen without any import; times 0.95 if repaired, 0.85 if partial.

Left out on purpose (needs more than syntax, or no drift type uses it): classification_report, model.score,
comparison / "baseline" context, split and data files, evaluation-integrity checks (see docs/part_a_plan.md).
Family relations (xgboost IS-A gradient boosting) are for the drift scoring step, not for extraction.
"""
import ast
import re
import textwrap
from collections import Counter
from dataclasses import asdict, dataclass

from component2.drift.mentions import normalise_target

MIN_CONFIDENCE = 0.5            # ast_mentions() ignores weaker decisions
MAX_REPAIRS = 25
MAX_LOGICAL_LINES = 2000
SOURCE_CONFIDENCE = {2: 0.95, 1: 0.85, 0: 0.70}      # import resolved / conventional alias / name only
STATUS_SCALE = {"ok": 1.0, "repaired": 0.95, "partial": 0.85}

# ---------- vocabulary (canonical names = mentions.py) ----------

ALGORITHM_CLASSES = {
    "random forest": ["RandomForestClassifier", "RandomForestRegressor"],
    "xgboost": ["XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor", "XGBRanker"],
    "lightgbm": ["LGBMClassifier", "LGBMRegressor", "LGBMRanker"],
    "catboost": ["CatBoostClassifier", "CatBoostRegressor", "CatBoostRanker", "CatBoost"],
    "gradient boosting": ["GradientBoostingClassifier", "GradientBoostingRegressor",
                          "HistGradientBoostingClassifier", "HistGradientBoostingRegressor"],
    "decision tree": ["DecisionTreeClassifier", "DecisionTreeRegressor"],
    "logistic regression": ["LogisticRegression", "LogisticRegressionCV"],
    "linear regression": ["LinearRegression", "Ridge", "RidgeCV", "Lasso", "LassoCV"],
    "svm": ["SVC", "SVR", "LinearSVC", "LinearSVR", "NuSVC", "NuSVR"],
    "knn": ["KNeighborsClassifier", "KNeighborsRegressor"],
    "naive bayes": ["GaussianNB", "MultinomialNB", "BernoulliNB", "ComplementNB", "CategoricalNB"],
    "neural network": ["MLPClassifier", "MLPRegressor", "Sequential", "Dense", "Linear"],
    "cnn": ["Conv1D", "Conv2D", "Conv3D", "Conv1d", "Conv2d", "Conv3d"],
    "lstm": ["LSTM"],
    "kmeans": ["KMeans", "MiniBatchKMeans"],
    "isolation forest": ["IsolationForest"],
    "stacking": ["StackingClassifier", "StackingRegressor"],
    "yolo": ["YOLO"],
}
ALGORITHM_BY_NAME = {name: algo for algo, names in ALGORITHM_CLASSES.items() for name in names}
BERT_CLASS = re.compile(r"^(?:Distil)?Bert(?:Model|For\w+)$|^Roberta(?:Model|For\w+)$")
BERT_TEXT = re.compile(r"bert|roberta", re.I)
YOLO_TEXT = re.compile(r"yolo", re.I)
NETWORK_BASES = {"Module", "Model", "LightningModule"}          # class Net(nn.Module)
NETWORK_ROOTS = {"torch", "tensorflow", "keras", "pytorch_lightning", "lightning"}

METRIC_FUNCTIONS = {
    "accuracy_score": "accuracy", "balanced_accuracy_score": "accuracy",
    "f1_score": "f1-score", "fbeta_score": "f1-score",
    "precision_score": "precision", "recall_score": "recall",
    "roc_auc_score": "roc auc", "roc_curve": "roc auc", "auc": "roc auc",
    "mean_squared_error": "mse", "root_mean_squared_error": "rmse",
    "mean_absolute_error": "mae", "r2_score": "r2", "log_loss": "log loss",
    "average_precision_score": "map", "jaccard_score": "iou",
}
METRIC_CLASSES = {                                              # keras / torchmetrics, only inside a `metrics` module
    "AUC": "roc auc", "Accuracy": "accuracy", "BinaryAccuracy": "accuracy", "CategoricalAccuracy": "accuracy",
    "Precision": "precision", "Recall": "recall", "F1Score": "f1-score", "RootMeanSquaredError": "rmse",
    "MeanSquaredError": "mse", "MeanAbsoluteError": "mae", "R2Score": "r2",
}
METRIC_WORDS = {
    "accuracy": "accuracy", "acc": "accuracy", "balanced_accuracy": "accuracy",
    "f1": "f1-score", "f1_score": "f1-score", "precision": "precision", "recall": "recall",
    "roc_auc": "roc auc", "auc": "roc auc", "rmse": "rmse", "root_mean_squared_error": "rmse",
    "mse": "mse", "mean_squared_error": "mse", "mae": "mae", "mean_absolute_error": "mae", "r2": "r2", "log_loss": "log loss", "logloss": "log loss", "binary_logloss": "log loss",
    "multi_logloss": "log loss", "average_precision": "map", "map": "map", "iou": "iou", "jaccard": "iou",
}
METRIC_KWARGS = {"scoring", "eval_metric", "metric", "metrics", "refit"}
METRIC_DICT_KEYS = {"eval_metric", "metric", "scoring", "metrics"}
TARGET_KWARGS = {"target", "target_col", "target_column", "target_name", "label_col", "label_column", "label_name"}
TARGET_NAME = re.compile(r"^(?:target|y|label)(?:_?(?:col|column|name|var|variable))$|^target$", re.I)
TARGET_SERIES = re.compile(r"^(?:y(?:_(?:all|full|train|test|val|valid|true))?|target|labels?)$", re.I)
TARGET_VALUE = re.compile(r"^[\w ]{1,60}$")
UNWRAP_METHODS = {"values", "to_numpy", "astype", "copy", "ravel", "flatten", "reset_index", "map", "replace",
                  "squeeze", "fillna", "apply"}
ARRAY_WRAPPERS = {"array", "asarray", "Series", "ravel"}

# imports by convention, so fragments without their import lines still resolve (lower confidence)
COMMON_ALIASES = {"np": "numpy", "pd": "pandas", "tf": "tensorflow", "nn": "torch.nn", "F": "torch.nn.functional",
                  "xgb": "xgboost", "lgb": "lightgbm", "lgbm": "lightgbm", "cb": "catboost", "keras": "keras",
                  "torch": "torch", "sklearn": "sklearn"}
KNOWN_ROOTS = {"sklearn", "xgboost", "lightgbm", "catboost", "keras", "tensorflow", "tf_keras", "torch",
               "torchmetrics", "pytorch_lightning", "lightning", "transformers", "ultralytics", "statsmodels",
               "pyspark", "cuml", "imblearn", "h2o", "mlxtend", "numpy", "math", "scipy"}
NEEDS_IMPORT = {"auc", "Sequential", "Dense", "Linear", "LSTM"}          # too generic as a bare name


@dataclass
class Decision:
    field: str              # target | algorithm | metric
    value: str              # short name, same vocabulary as mentions.py
    raw: str                # as written: "RandomForestClassifier", "f1_macro", "Churn"
    line: int
    confidence: float
    evidence: str           # the source line
    count: int = 1          # how often it occurs in this text

    def as_dict(self):
        return {**asdict(self), "layer": "ast"}


@dataclass
class Extraction:
    decisions: list
    status: str             # ok | repaired | partial | unparsed

    def mentions(self):
        """Same shape as mentions.find_mentions: {'target'|'algorithm'|'metric': Counter}, one per distinct value."""
        out = {"target": Counter(), "algorithm": Counter(), "metric": Counter()}
        for d in self.decisions:
            if d.confidence >= MIN_CONFIDENCE:
                out[d.field][d.value] += 1
        return out


# ---------- parsing that survives fragments and notebooks ----------

NOT_PYTHON_CELL = re.compile(r"^%%(?!time\b|timeit\b|capture\b|python3?\b)")
TIMED_STATEMENT = re.compile(r"^(\s*)%(?:time|timeit)\b(?:\s+-\w+)*\s+(\S.*)$")      # %time m.fit(X, y) runs m.fit(X, y)


def _prepare(code):
    """Magics and shell lines become `pass`; None for a non-Python cell magic (%%bash, %%sql ...)."""
    lines = code.replace("\r\n", "\n").split("\n")
    first = next((l.strip() for l in lines if l.strip()), "")
    if NOT_PYTHON_CELL.match(first):
        return None
    out = []
    for line in lines:
        s = line.lstrip()
        timed = TIMED_STATEMENT.match(line)
        if timed:
            out.append(timed.group(1) + timed.group(2))
        elif s.startswith(("%", "!")) or (s.endswith("?") and s.rstrip("?").isidentifier()):
            out.append(line[:len(line) - len(s)] + "pass")
        else:
            out.append(line)
    return textwrap.dedent("\n".join(out)).split("\n")


def _try_parse(source):
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


CALL_START = re.compile(r"[A-Za-z_][\w.]*\s*\(")
CLOSER = {"(": ")", "[": "]", "{": "}"}


def _salvage(line_no, text):
    """Statements recovered from a line that does not parse: each `name(...)` in it, with the brackets the
    diff cut off closed again.  '"rf": RandomForestClassifier(**p, n_jobs=-1),'  ->  RandomForestClassifier(**p, n_jobs=-1)"""
    out, done = [], 0
    for m in CALL_START.finditer(text):
        if m.start() < done:
            continue                                   # inside a call that was already recovered
        fragment, open_, end = text[m.start():], [], None
        for i, ch in enumerate(fragment):
            if ch in CLOSER:
                open_.append(CLOSER[ch])
            elif ch in ")]}":
                if open_ and open_[-1] == ch:
                    open_.pop()
                    if not open_:
                        end = i + 1
                        break
                else:
                    break
        else:
            end = len(fragment)
        closed = fragment[:end] + "".join(reversed(open_)) if end else ""
        tree = _try_parse("\n" * (line_no - 1) + closed) if closed else None
        if tree:
            out.extend(tree.body)
            done = m.start() + end
    return out


def _repair(lines):
    """Fix the line a SyntaxError points at, again and again (at most MAX_REPAIRS): a stray indent is removed,
    an empty block gets `pass`, anything else is replaced by `pass`. -> tree or None."""
    lines, blanked = list(lines), []
    for _ in range(MAX_REPAIRS + 1):
        try:
            tree = ast.parse("\n".join(lines))
            for n, text in blanked:                       # what was blanked may still hold a call
                tree.body.extend(_salvage(n, text))
            return tree
        except SyntaxError as e:
            msg, n = str(e.msg), e.lineno or 0
            if "expected an indented block" in msg:
                opener = re.search(r"on line (\d+)", msg)
                j = int(opener.group(1)) - 1 if opener else \
                    max((i for i in range(min(n - 1, len(lines))) if lines[i].strip()), default=-1)
                if not 0 <= j < len(lines):
                    return None
                lines[j] = lines[j] + " pass" if lines[j].rstrip().endswith(":") else "pass"
            elif not 0 < n <= len(lines):
                return None
            elif "indent" in msg:
                lines[n - 1] = lines[n - 1].lstrip()
            else:
                blanked.append((n, lines[n - 1]))
                lines[n - 1] = "pass"
        except (ValueError, RecursionError, MemoryError):
            return None
    return None


def _has_code(tree):
    """False for an empty module, comments, a docstring or a lone name: nothing a decision could come from."""
    return any(not isinstance(s, ast.Pass)
               and not (isinstance(s, ast.Expr) and isinstance(s.value, (ast.Name, ast.Constant, ast.Attribute)))
               for s in tree.body)


def _logical_lines(lines):
    """[(first line number, text)]: physical lines joined while a bracket is still open."""
    out, buf, start, depth = [], [], 0, 0
    for n, line in enumerate(lines, start=1):
        if not buf:
            start = n
        buf.append(line.strip())
        depth = max(0, depth + sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}"))
        if depth == 0:
            out.append((start, " ".join(buf)))
            buf = []
    if buf:
        out.append((start, " ".join(buf)))
    return out[:MAX_LOGICAL_LINES]


def _partial(lines):
    """A module made of every logical line that parses on its own (line numbers kept). None if none do."""
    body = []
    for start, text in _logical_lines(lines):
        if text and not text.endswith(":"):
            tree = _try_parse("\n" * (start - 1) + text)
            body.extend(tree.body if tree else _salvage(start, text))
    return ast.Module(body=body, type_ignores=[]) if body else None


# ---------- the extractor ----------

class _Extractor:
    def __init__(self, tree, lines, scale):
        self.lines, self.scale, self.found = lines, scale, []
        self.alias = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for a in node.names:
                    if a.name != "*":
                        self.alias[a.asname or a.name] = f"{node.module}.{a.name}"
        self.defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        self.rmse = self._rmse_calls(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                self.call(node)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                self.assignment(node)
            elif isinstance(node, ast.ClassDef):
                self.class_def(node)
            elif isinstance(node, ast.Dict):
                self.params_dict(node)

    # -- helpers
    def resolve(self, expr):
        """-> (dotted name, level): level 2 import, 1 conventional alias, 0 unknown. (None, 0) if not a name."""
        if isinstance(expr, ast.Name):
            if expr.id in self.alias:
                return self.alias[expr.id], 2
            if expr.id in COMMON_ALIASES:
                return COMMON_ALIASES[expr.id], 1
            return expr.id, 0
        if isinstance(expr, ast.Attribute):
            base, level = self.resolve(expr.value)
            return (f"{base}.{expr.attr}", level) if base else (None, 0)
        return None, 0

    def allowed(self, name, level):
        last = name.split(".")[-1]
        if level:
            return name.split(".")[0] in KNOWN_ROOTS
        return last not in NEEDS_IMPORT and last not in self.defined      # def Ridge(...) here: not sklearn's

    def add(self, field, value, raw, node, level):
        line = getattr(node, "lineno", 0)
        text = self.lines[line - 1].strip()[:120] if 0 < line <= len(self.lines) else ""
        self.found.append(Decision(field, value, str(raw), line, round(SOURCE_CONFIDENCE[level] * self.scale, 3), text))

    def _rmse_calls(self, tree):
        """ids of mean_squared_error calls that are really RMSE: np.sqrt(mse(...)), mse(...) ** 0.5"""
        ids = set()
        for node in ast.walk(tree):
            inner = None
            if isinstance(node, ast.Call) and node.args and isinstance(node.func, (ast.Name, ast.Attribute)) \
                    and (node.func.id if isinstance(node.func, ast.Name) else node.func.attr) == "sqrt":
                inner = node.args[0]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) \
                    and isinstance(node.right, ast.Constant) and node.right.value == 0.5:
                inner = node.left
            if isinstance(inner, ast.Call):
                ids.add(id(inner))
        return ids

    def metric_values(self, expr, node):
        """Metrics named by a scoring= / metrics= / eval_metric= value: strings, function references, lists."""
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            value = metric_from_string(expr.value)
            if value:
                self.add("metric", value, expr.value, node, 2)
        elif isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            for item in expr.elts:
                self.metric_values(item, node)
        elif isinstance(expr, ast.Dict):
            for item in expr.values:
                self.metric_values(item, node)
        elif isinstance(expr, (ast.Name, ast.Attribute)):
            name, level = self.resolve(expr)
            last = name.split(".")[-1] if name else ""
            if last in METRIC_FUNCTIONS and self.allowed(name, level):
                self.add("metric", METRIC_FUNCTIONS[last], last, node, level)

    def column(self, expr):
        """The column name in df['col'], df[['col']], df['col'].values, np.array(df['col']), df.pop('col') ..."""
        for _ in range(6):
            if isinstance(expr, ast.Subscript):
                key = expr.slice
                if isinstance(key, ast.List) and len(key.elts) == 1:
                    key = key.elts[0]
                return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
            if isinstance(expr, ast.Attribute):
                expr = expr.value
            elif isinstance(expr, ast.Call) and expr.args and isinstance(expr.func, (ast.Name, ast.Attribute)) \
                    and (expr.func.id if isinstance(expr.func, ast.Name) else expr.func.attr) in ARRAY_WRAPPERS:
                expr = expr.args[0]
            elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
                if expr.func.attr == "pop" and expr.args and isinstance(expr.args[0], ast.Constant) \
                        and isinstance(expr.args[0].value, str):
                    return expr.args[0].value
                if expr.func.attr not in UNWRAP_METHODS:
                    return None
                expr = expr.func.value
            else:
                return None
        return None

    def target(self, name, raw, node, level=1):          # a target is a heuristic: never import-certain
        if isinstance(name, str) and TARGET_VALUE.match(name):
            self.add("target", normalise_target(name), raw if raw is not None else name, node, level)

    # -- node handlers
    def call(self, node):
        name, level = self.resolve(node.func)
        if name and self.allowed(name, level):
            last = name.split(".")[-1]
            if last in ALGORITHM_BY_NAME:
                self.add("algorithm", ALGORITHM_BY_NAME[last], last, node, level)
            elif BERT_CLASS.match(last):
                self.add("algorithm", "bert", last, node, level)
            if last in METRIC_FUNCTIONS:
                squared_false = any(k.arg == "squared" and isinstance(k.value, ast.Constant) and k.value.value is False
                                    for k in node.keywords)
                rmse = last == "mean_squared_error" and (id(node) in self.rmse or squared_false)
                self.add("metric", "rmse" if rmse else METRIC_FUNCTIONS[last], last, node, level)
            elif last in METRIC_CLASSES and "metrics" in name.lower():
                self.add("metric", METRIC_CLASSES[last], last, node, level)
            if last == "make_scorer" and node.args:
                self.metric_values(node.args[0], node)
        if isinstance(node.func, ast.Attribute) or isinstance(node.func, ast.Name):
            last = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            first = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str) else ""
            if last == "from_pretrained" and BERT_TEXT.search(first):
                self.add("algorithm", "bert", first, node, 2)
            elif last == "load" and YOLO_TEXT.search(first) and "hub" in (name or ""):
                self.add("algorithm", "yolo", first, node, 2)
            elif last == "train_test_split" and len(node.args) >= 2:
                self.target(self.column(node.args[1]), None, node)
            elif last == "fit" and len(node.args) == 2 and isinstance(node.args[1], ast.Subscript):
                self.target(self.column(node.args[1]), None, node)
        for kw in node.keywords:
            if kw.arg in METRIC_KWARGS:
                self.metric_values(kw.value, node)
            elif kw.arg in TARGET_KWARGS and isinstance(kw.value, ast.Constant):
                self.target(kw.value.value, kw.value.value, node)

    def assignment(self, node):
        pairs = []
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value = node.value
        for t in targets:
            if isinstance(t, ast.Tuple) and isinstance(value, ast.Tuple) and len(t.elts) == len(value.elts):
                pairs += list(zip(t.elts, value.elts))
            else:
                pairs.append((t, value))
        for t, v in pairs:
            if not isinstance(t, ast.Name) or v is None:
                continue
            if isinstance(v, ast.Constant) and isinstance(v.value, str) and TARGET_NAME.match(t.id):
                self.target(v.value, v.value, node)                      # TARGET_COL = 'Churn'
            elif TARGET_SERIES.match(t.id):                              # y = df['Churn']; `label = x['k']` is weaker
                self.target(self.column(v), None, node, 0 if t.id.lower().startswith("label") else 1)

    def class_def(self, node):
        for base in node.bases:
            name, level = self.resolve(base)
            if name and level and name.split(".")[-1] in NETWORK_BASES and name.split(".")[0] in NETWORK_ROOTS:
                self.add("algorithm", "neural network", name.split(".")[-1], node, level)

    def params_dict(self, node):
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value in METRIC_DICT_KEYS:
                self.metric_values(value, node)


def metric_from_string(text):
    """'f1_macro' -> 'f1-score', 'neg_root_mean_squared_error' -> 'rmse', 'roc_auc_ovr' -> 'roc auc', unknown -> None."""
    s = re.sub(r"^neg_", "", text.strip().lower().replace("-", "_").replace(" ", "_"))
    while (t := re.sub(r"_(?:macro|micro|weighted|samples|ovr|ovo|binary)$", "", s)) != s:
        s = t
    return METRIC_WORDS.get(s)


def _finalise(found):
    """One decision per (field, value): best confidence, first line, how often. 'neural network' is dropped
    when the same text clearly names its kind (cnn, lstm, bert): the specific name wins."""
    best = {}
    for d in found:
        first = best.setdefault((d.field, d.value), d)
        if first is not d:
            first.count += 1
            first.confidence = max(first.confidence, d.confidence)
            if d.line < first.line:
                first.line, first.evidence = d.line, d.evidence
    specific = {v for f, v in best if f == "algorithm" and v in {"cnn", "lstm", "bert"}}
    if specific:
        best.pop(("algorithm", "neural network"), None)
    return sorted(best.values(), key=lambda d: (d.line, d.field, d.value))


def extract_decisions(code):
    """code: Python source, a notebook cell or a diff's added lines. -> Extraction (see the module text)."""
    lines = _prepare(code) if isinstance(code, str) else []
    if lines is None:
        return Extraction([], "not_python")
    if not any(l.strip() for l in lines):
        return Extraction([], "unparsed")
    for status, parse in (("ok", lambda: _try_parse("\n".join(lines))), ("repaired", lambda: _repair(lines)),
                          ("partial", lambda: _partial(lines))):
        tree = parse()
        if tree is not None and _has_code(tree):
            break
    else:
        return Extraction([], "unparsed")
    return Extraction(_finalise(_Extractor(tree, lines, STATUS_SCALE[status]).found), status)


def code_of_activity(text):
    """A code_change activity starts with a 'File: path' line; the rest is the code."""
    return text.split("\n", 1)[1] if text.startswith("File: ") and "\n" in text else text
