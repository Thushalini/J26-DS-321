"""Part A step 2a: the AST decision extractor. Pure Python, no database or model."""
import pytest

from component2.drift.extract_ast import code_of_activity, extract_decisions, metric_from_string
from component2.drift.mentions import find_mentions


def found(code):
    """{(field, value)} an extraction found, plus its status."""
    e = extract_decisions(code)
    return {(d.field, d.value) for d in e.decisions}, e.status


def one(code, field, value):
    return next(d for d in extract_decisions(code).decisions if (d.field, d.value) == (field, value))


# ---------- algorithms ----------

def test_import_alias_and_module_path_are_resolved():
    code = ("import sklearn.ensemble as ens\nfrom sklearn.linear_model import LogisticRegression as LR\n"
            "import xgboost as xgb\n"
            "a = ens.RandomForestRegressor()\nb = LR(C=2)\nc = xgb.XGBClassifier()\n")
    got, status = found(code)
    assert status == "ok"
    assert got == {("algorithm", "random forest"), ("algorithm", "logistic regression"), ("algorithm", "xgboost")}
    assert one(code, "algorithm", "random forest").confidence == 0.95


def test_a_list_of_names_is_not_a_model():
    code = ('ALGORITHMS = {"xgboost": [r"xgboost"], "random forest": ["RandomForestClassifier"]}\n'
            '# we should try a random forest and LSTM later\nprint("xgboost")\n')
    assert found(code) == (set(), "ok")           # the regex layer counts all of these


def test_import_only_is_not_use():
    assert found("from sklearn.svm import SVC\n")[0] == set()


def test_user_defined_class_with_a_model_name_is_ignored():
    assert found("from mymodels import RandomForestClassifier\nm = RandomForestClassifier()\n")[0] == set()


def test_unseen_phrasings_the_regex_layer_misses():
    assert find_mentions("clf = LinearSVC()")["algorithm"] == {}                   # regex: no pattern
    assert found("from sklearn.svm import LinearSVC\nclf = LinearSVC()")[0] == {("algorithm", "svm")}


def test_deep_learning_families():
    code = ("import torch.nn as nn\nclass Net(nn.Module):\n    def __init__(self):\n"
            "        self.fc = nn.Linear(4, 2)\n")
    assert found(code)[0] == {("algorithm", "neural network")}
    cnn = ("from tensorflow.keras.models import Sequential\nfrom tensorflow.keras.layers import Conv2D, Dense\n"
           "m = Sequential()\nm.add(Conv2D(32, 3))\nm.add(Dense(10))\n")
    assert found(cnn)[0] == {("algorithm", "cnn")}                        # the specific name wins over 'neural network'
    assert found("from transformers import AutoModel\nm = AutoModel.from_pretrained('bert-base-uncased')")[0] \
        == {("algorithm", "bert")}
    assert found("import torch\nm = torch.hub.load('ultralytics/yolov5', 'yolov5s')")[0] == {("algorithm", "yolo")}


def test_generic_names_need_their_import():
    assert found("m = Sequential()\nd = Dense(3)\nr = auc(a, b)\nl = LSTM(8)")[0] == set()   # too generic without their import
    assert found("from keras.layers import LSTM\nl = LSTM(8)")[0] == {("algorithm", "lstm")}
    assert ("algorithm", "random forest") in found("m = RandomForestClassifier()")[0]
    assert one("m = RandomForestClassifier()", "algorithm", "random forest").confidence == 0.7   # no import seen


def test_conventional_alias_without_import_line():
    d = one("m = xgb.XGBClassifier()", "algorithm", "xgboost")
    assert d.confidence == 0.85


# ---------- metrics ----------

def test_metric_calls_and_scoring_arguments():
    code = ("from sklearn.metrics import accuracy_score, roc_auc_score, make_scorer, f1_score\n"
            "accuracy_score(y, p)\nroc_auc_score(y, s)\n"
            "GridSearchCV(m, g, scoring=['precision_macro', 'neg_log_loss'])\n"
            "params = {'eval_metric': 'auc', 'objective': 'binary:logistic'}\n"
            "sc = make_scorer(f1_score, average='macro')\n")
    assert found(code)[0] == {("metric", "accuracy"), ("metric", "roc auc"), ("metric", "precision"),
                              ("metric", "log loss"), ("metric", "f1-score")}


def test_rmse_is_not_read_as_mse():
    sqrt = "from sklearn.metrics import mean_squared_error\nr = np.sqrt(mean_squared_error(a, b))"
    power = "from sklearn.metrics import mean_squared_error\nr = mean_squared_error(a, b) ** 0.5"
    flag = "from sklearn.metrics import mean_squared_error\nr = mean_squared_error(a, b, squared=False)"
    plain = "from sklearn.metrics import mean_squared_error\nr = mean_squared_error(a, b)"
    for code in (sqrt, power, flag):
        assert found(code)[0] == {("metric", "rmse")}
    assert found(plain)[0] == {("metric", "mse")}
    assert find_mentions(sqrt)["metric"]["mse"] == 1                      # what the regex layer does


def test_distance_metrics_are_not_evaluation_metrics():
    assert found("KNeighborsClassifier(metric='l2')\nSVC(metric='precomputed')")[0] \
        == {("algorithm", "knn"), ("algorithm", "svm")}


@pytest.mark.parametrize("text, expected", [
    ("f1_macro", "f1-score"), ("neg_root_mean_squared_error", "rmse"), ("roc_auc_ovr_weighted", "roc auc"),
    ("accuracy", "accuracy"), ("neg_mean_absolute_error", "mae"), ("logloss", "log loss"), ("euclidean", None),
    ("l2", None), ("error", None)])
def test_metric_names(text, expected):
    assert metric_from_string(text) == expected


def test_keras_metric_classes_need_a_metrics_module():
    code = "import tensorflow as tf\nm.compile(metrics=[tf.keras.metrics.AUC(), 'accuracy'])"
    assert found(code)[0] == {("metric", "roc auc"), ("metric", "accuracy")}
    assert found("from mylib import AUC\nx = AUC()")[0] == set()


# ---------- target ----------

def test_target_from_assignments_and_calls():
    for code in ["y = df['Sale Price']", "y = df[['SalePrice']]", "y_train = train['sale_price'].values",
                 "y = np.array(df['SalePrice'])", "y = df.pop('SalePrice')",
                 "TARGET_COL = 'SalePrice'", "target = \"Sale_Price\"", "X, y = df.drop('a', axis=1), df['SalePrice']",
                 "train_test_split(X, df['SalePrice'], test_size=.2)", "model.fit(X, df['SalePrice'])",
                 "setup(data, target='SalePrice')"]:
        assert found(code)[0] == {("target", "saleprice")}, code


def test_things_that_are_not_a_target():
    for code in ["label = 'Train accuracy'", "plt.plot(x, y, label='Train')", "y = df.values", "X = df['a']",
                 "x = df['a']", "y = df[col]", "sns.boxplot(x='a', y='price')"]:
        assert found(code)[0] == set(), code


# ---------- messy input ----------

def test_magics_and_shell_lines_in_notebook_cells():
    code = "%matplotlib inline\n!pip install xgboost\n%time m = RandomForestClassifier()\ny = df['Churn']"
    assert found(code) == ({("algorithm", "random forest"), ("target", "churn")}, "ok")


def test_non_python_cell_magic_is_not_code():
    e = extract_decisions("%%bash\npip install xgboost\nRandomForestClassifier()")
    assert (e.decisions, e.status) == ([], "not_python")
    assert extract_decisions("%%time\nm = RandomForestClassifier()").status == "ok"


def test_a_diff_fragment_is_repaired_or_parsed_line_by_line():
    # lines a commit ADDED: a dangling call, a stray indent, a block start whose body is missing
    code = ("from sklearn.ensemble import RandomForestClassifier\n"
            "        n_jobs=-1)\n"
            "    clf = RandomForestClassifier(n_estimators=100)\n"
            "for fold in folds:\n")
    got, status = found(code)
    assert status in ("repaired", "partial") and ("algorithm", "random forest") in got
    assert one(code, "algorithm", "random forest").confidence < 0.95        # less sure than a clean parse


def test_a_call_split_over_added_lines_is_joined():
    code = ("    junk(((\n"
            "    model = XGBClassifier(\n"
            "        n_estimators=300,\n"
            "        learning_rate=0.1)\n")
    got, status = found(code)
    assert ("algorithm", "xgboost") in got and status in ("repaired", "partial")


def test_text_without_code_is_reported_so_the_caller_can_fall_back():
    for code in ["", "   \n", "Random forest was better than SVM.", None, "\x00\x00", "# only a comment\n\n",
                 "## Model Assessment\nList of variables needed:", "Results", '"""just a docstring"""']:
        e = extract_decisions(code)
        assert (e.decisions, e.status) == ([], "unparsed"), code


def test_code_of_activity_drops_the_file_header():
    assert code_of_activity("File: a/b.py\nx = 1") == "x = 1"
    assert code_of_activity("x = 1") == "x = 1"


# ---------- output shape ----------

def test_decisions_are_deduplicated_and_counted():
    code = "a = SVC()\nb = SVC()\nc = LogisticRegression()\n"
    d = one(code, "algorithm", "svm")
    assert d.count == 2 and d.line == 1 and d.evidence == "a = SVC()"
    assert d.as_dict()["layer"] == "ast"


def test_mentions_have_the_same_shape_as_the_regex_layer():
    code = "from sklearn.svm import SVC\nSVC()\nSVC()\ny = df['Churn']\ncross_val_score(m, X, y, scoring='f1')"
    m = extract_decisions(code).mentions()
    assert set(m) == {"target", "algorithm", "metric"}
    assert m["algorithm"] == {"svm": 1} and m["metric"] == {"f1-score": 1} and m["target"] == {"churn": 1}


# ---------- salvage and shadowing (found by checking real data) ----------

def test_calls_are_recovered_from_dict_entries_and_cut_off_calls():
    entries = ('    "random_forest": RandomForestClassifier(**params["rf"], monotonic_cst=directions(),\n'
               '    "gb": HistGradientBoostingClassifier(**p),')
    got, status = found(entries)
    assert got == {("algorithm", "random forest"), ("algorithm", "gradient boosting")} and status == "repaired"
    got, _ = found("grid = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), param_grid,")
    assert got == {("algorithm", "random forest")}


def test_a_name_the_text_defines_itself_is_not_the_library_class():
    assert found("def Ridge(predict, target):\n    pass\nm = Ridge(a, b)")[0] == set()
    assert found("ridge = Ridge(random_state=42)")[0] == {("algorithm", "linear regression")}      # no def: sklearn's
    assert found("best = YOLO(path)")[0] == {("algorithm", "yolo")}
