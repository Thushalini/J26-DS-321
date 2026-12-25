"""
Stage progress: the checklist that says what 100% of each lifecycle stage is.

DRAFT until the supervisors approve it. The tasks are the ones proposed in docs/stage_task_taxonomy_draft.md,
taken from Studer et al. 2021, "Towards CRISP-ML(Q)". `source` is the paper's section and task name; `label` is
the same task in plain words for the dashboard. How the tasks map onto our 7 stages is this project's own choice.

Clues that a task was worked on (regular expressions, all optional):
  code     looked for in code only, after comments and quoted text are removed, so a list of words is not evidence
  commit   looked for in commit messages. Only phrases that can hardly mean anything else: on our 45 repos, loose ones
           like "remove duplicate ..." or "handle a missing ..." mostly matched unrelated software work
  path     looked for in file names
A task without clues can't be seen in a repository: only the team can confirm it.

To change the checklist, edit this file only. Keep a task's id when rewording it: the team's ticks are saved under it.
"""

SOURCE = "CRISP-ML(Q), Studer et al. 2021"

CHECKLIST = {
    "data_cleaning": [
        {"id": "data_collection", "label": "Collect the data", "source": "3.1.4 Data Collection",
         "code": [r"\bread_(?:csv|excel|json|parquet|sql\w*)\(", r"\bload_dataset\(", r"\bfetch_openml\("],
         "commit": [r"\b(?:add|upload|collect)(?:ed|ing)?\b[^\n]{0,20}\bdatasets?\b"]},
        {"id": "data_selection", "label": "Select or remove records", "source": "3.2.1 Data selection",
         "code": [r"\.drop_duplicates\(", r"\.drop\(\s*index", r"\.query\("],
         "commit": [r"\bdrop(?:ped)? duplicates\b", r"\bduplicate (?:rows|records)\b"]},
        {"id": "noise_reduction", "label": "Handle noise and outliers", "source": "3.2.2 Noise reduction",
         "code": [r"\bIQR\b", r"\bzscore\(", r"\bwinsorize\(", r"\bsavgol_filter\(", r"\bmedfilt\(", r"\bGaussianBlur\(",
                  r"\w*(?:remove|drop|cap|handle|detect)_outliers?\w*"],
         "commit": [r"\b(?:remov|handl|detect|treat)\w*\b[^\n]{0,15}\boutliers?\b"]},
        {"id": "data_imputation", "label": "Handle missing values", "source": "3.2.2 Data imputation",
         "code": [r"\.fillna\(", r"\.dropna\(", r"\b(?:Simple|KNN|Iterative)Imputer\(", r"\.interpolate\("],
         "commit": [r"\bmissing values\b", r"\bimput(?:e|ed|ing|ation)\b"]},
        {"id": "file_format", "label": "Standardise data types and file formats", "source": "3.2.4 File format",
         "code": [r"\bto_datetime\(", r"\.astype\(", r"\.to_parquet\(", r"\bto_numeric\("]},
    ],
    "eda": [
        {"id": "data_quality", "label": "Explore the data and check its quality", "source": "3.1.5 Data Quality Verification",
         "code": [r"\.describe\(", r"\.info\(\s*\)", r"\.is(?:null|na)\(", r"\.value_counts\(", r"\.corr\(",
                  r"\bsns\.\w+\(", r"\bplt\.(?:hist|boxplot|scatter)\("],
         "commit": [r"\bEDA\b", r"\bexplorat(?:ory|ion)\b"]},
    ],
    "feature_engineering": [
        {"id": "feature_selection", "label": "Select the useful features", "source": "3.2.1 Feature selection",
         "code": [r"\bSelectKBest\(", r"\bRFE(?:CV)?\(", r"\bVarianceThreshold\(", r"\bmutual_info_\w+\(",
                  r"\bSelectFromModel\(", r"\bSequentialFeatureSelector\("],
         "commit": [r"\bfeature selection\b"]},
        {"id": "unbalanced_classes", "label": "Handle unbalanced classes", "source": "3.2.1 Unbalanced Classes",
         "code": [r"\b(?:SMOTE\w*|ADASYN|Random(?:Over|Under)Sampler|WeightedRandomSampler)\(", r"\bclass_weight\s*=",
                  r"\bscale_pos_weight\s*="],
         "commit": [r"\bSMOTE\b", r"\bclass (?:im)?balancing\b"]},
        {"id": "feature_construction", "label": "Create or encode features", "source": "3.2.3 Feature engineering",
         "code": [r"\bget_dummies\(", r"\b(?:OneHot|Label|Ordinal|Target)Encoder\(",
                  r"\b(?:Tfidf|Count)Vectorizer\(", r"\bPolynomialFeatures\(", r"\bPCA\(", r"\bSentenceTransformer\("],
         "commit": [r"\bfeature engineering\b"]},
        {"id": "data_augmentation", "label": "Augment the data", "source": "3.2.3 Data augmentation",
         "code": [r"\bImageDataGenerator\(", r"\bRandom(?:HorizontalFlip|Rotation|ResizedCrop|Flip)\(",
                  r"\balbumentations\b", r"\bnlpaug\b"],
         "commit": [r"\bdata augmentation\b"]},
        {"id": "normalization", "label": "Scale or normalise the features", "source": "3.2.4 Normalization",
         "code": [r"\b(?:Standard|MinMax|Robust|MaxAbs)Scaler\(", r"\bNormalizer\(", r"\btransforms\.Normalize\(",
                  r"\bnormalize_embeddings\s*="]},
    ],
    "model_development": [
        {"id": "literature_research", "label": "Study how similar problems were solved",
         "source": "3.3 Literature research on similar problems"},
        {"id": "quality_measures", "label": "Decide how the model will be judged",
         "source": "3.3 Define quality measures of the model", "from_plan": "metric",
         "code": [r"\bmake_scorer\(", r"\bscoring\s*="]},
        {"id": "model_selection", "label": "Compare and choose a model", "source": "3.3 Model Selection",
         "code": [r"\b(?:Grid|Randomized|Bayes)SearchCV\(", r"\boptuna\.\w+", r"\bcompare_models\("],
         "commit": [r"\bmodel (?:selection|comparison)\b"]},
        {"id": "domain_knowledge", "label": "Use domain knowledge in the model", "source": "3.3 Incorporate domain knowledge"},
        {"id": "model_training", "label": "Train the model", "source": "3.3 Model training",
         "code": [r"\.fit\(", r"\btrainer\.train\(", r"\bmodel\.train\(", r"\.backward\("]},
        {"id": "pretrained_models", "label": "Use pre-trained models or unlabelled data",
         "source": "3.3 Using unlabeled data and pre-trained models",
         "code": [r"\.from_pretrained\(", r"\bSentenceTransformer\(", r"\bpretrained\s*=\s*True", r"\bhub\.load\("]},
        {"id": "model_compression", "label": "Make the model smaller or faster", "source": "3.3 Model Compression",
         "code": [r"\bquantize_\w+\(", r"\bTFLiteConverter\b", r"\bprune\.\w+\("],
         "commit": [r"\b(?:quanti[sz]|distill)\w*\b[^\n]{0,20}\bmodel\b"]},
        {"id": "ensemble_methods", "label": "Combine several models", "source": "3.3 Ensemble methods",
         "code": [r"\b(?:Voting|Stacking|Bagging)(?:Classifier|Regressor)\("],
         "commit": [r"\bensembl(?:e|ed|ing)\b"]},
    ],
    "model_evaluation": [
        {"id": "validate_performance", "label": "Measure the model's performance", "source": "3.4 Validate performance",
         "code": [r"\b(?:accuracy|f1|precision|recall|roc_auc|r2)_score\(", r"\bclassification_report\(",
                  r"\bconfusion_matrix\(", r"\blog_loss\(", r"\bbrier_score_loss\(", r"\bmean_(?:squared|absolute)_error\(", r"\bcross_val_(?:score|predict)\(",
                  r"\bcross_validate\(", r"\bmodel\.evaluate\("]},
        {"id": "robustness", "label": "Test how robust the model is", "source": "3.4 Determine robustness",
         "code": [r"\b(?:Stratified)?GroupKFold\(", r"\bLeaveOneGroupOut\(", r"\b\w*(?:robustness|ablation|adversarial)\w*\("],
         "commit": [r"\bablation\b"]},
        {"id": "success_criteria", "label": "Compare the results with the project's goal",
         "source": "3.4 Compare results with defined success criteria",
         "code": [r"\bDummy(?:Classifier|Regressor)\("],
         "commit": [r"\bsuccess criteria\b"]},
    ],
    "deployment_mlops": [
        {"id": "inference_hardware", "label": "Decide what hardware the model runs on", "source": "3.5 Define inference hardware"},
        {"id": "production_evaluation", "label": "Test the model under real conditions",
         "source": "3.5 Model evaluation under production condition",
         "commit": [r"\b(?:load|stress) test\w*", r"\bcanary\b"], "path": [r"(^|/)locustfile\.py$"]},
        {"id": "user_acceptance", "label": "Check that users accept it and can use it",
         "source": "3.5 Assure user acceptance and usability"},
        {"id": "minimise_errors", "label": "Reduce the risk of errors (automated tests)",
         "source": "3.5 Minimize the risks of unforeseen errors",
         "path": [r"(^|/)test_[^/]+\.py$", r"(^|/)[^/]+_test\.py$", r"(^|/)\.github/workflows/[^/]+\.ya?ml$"]},
        {"id": "deployment_strategy", "label": "Make the model available (API, app or container)",
         "source": "3.5 Deployment strategy",
         "code": [r"\bFastAPI\(", r"\bFlask\(", r"\bst\.(?:title|write|button|sidebar)\b", r"\bgr\.(?:Interface|Blocks)\("],
         "path": [r"(^|/)Dockerfile$", r"(^|/)(?:docker-)?compose\.ya?ml$", r"(^|/)(?:Procfile|vercel\.json|render\.yaml)$"]},
        {"id": "monitoring", "label": "Monitor the running model", "source": "3.6 Monitor",
         "code": [r"\b(?:prometheus_client|evidently|whylogs|nannyml|sentry_sdk)\b"]},
        {"id": "model_update", "label": "Plan how the model is updated", "source": "3.6 Update",
         "code": [r"\bregister_model\(", r"\bdef retrain\w*\("]},
    ],
    "documentation": [
        {"id": "method_reproducibility", "label": "Let others run the project (setup files)",
         "source": "3.3.1 Method reproducibility",
         "path": [r"(^|/)requirements[^/]*\.txt$", r"(^|/)environment\.ya?ml$", r"(^|/)pyproject\.toml$", r"(^|/)Pipfile$"]},
        {"id": "result_reproducibility", "label": "Make results repeatable (fixed random seeds)",
         "source": "3.3.1 Result reproducibility",
         "code": [r"\brandom_state\s*=", r"\brandom\.seed\(", r"\bmanual_seed\(", r"\bset_seed\(", r"\bdefault_rng\(\s*\w"]},
        {"id": "experiment_documentation", "label": "Write down the experiments and results",
         "source": "3.3.1 Experimental Documentation", "code": [r"\b(?:mlflow|wandb)\.\w+\("],
         "path": [r"(^|/)readme(\.\w+)?$", r"(^|/)docs?/.+\.(?:md|rst|docx|pdf)$", r"(^|/)[^/]*report[^/]*\.(?:md|docx|pdf)$"]},
        {"id": "document_review", "label": "Review the project documents", "source": "3.1.6 Review of Output Documents"},
    ],
}

TASK_IDS = {task["id"] for tasks in CHECKLIST.values() for task in tasks}
