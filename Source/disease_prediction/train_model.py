"""
Sprint 5: Disease Prediction ML Model Training & Evaluation Pipeline
===================================================================
Project: Early Health Disease Prediction using AI Chatbot (NLP-Based)
Department of CSE (Data Science), SKIT Jaipur

Supports two strictly separated dataset modes:
  1. `public` (Dataset A - default):
     Trained and benchmarked on Data/Public/symptom2disease_clean.csv
     (Symptom2Disease, CC0 Public Domain, 1,153 unique rows, 24 classes).
  2. `regional` (Dataset B):
     Strictly trains ONLY on records in Data/Processed/disease_annotation_template.csv
     with `label_status == 'verified'` and non-empty `verified_disease_label`.

Implements a leak-free Scikit-learn Pipeline (TfidfVectorizer + Classifier)
comparing 4 algorithms via StratifiedKFold GridSearchCV on the training split
only, keeping the held-out test split untouched until final evaluation.
"""

import argparse
import json
import os
import sys
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning, module=r"sklearn\.utils\._response")

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
SOURCE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)

from nlp_processing.dialect_lexicon import DIALECT_STOPWORDS

DEFAULT_PUBLIC_PATH = os.path.join(REPO_DIR, "Data", "Public", "symptom2disease_clean.csv")
DEFAULT_REGIONAL_PATH = os.path.join(REPO_DIR, "Data", "Processed", "disease_annotation_template.csv")
DEFAULT_INTENT_PATH = os.path.join(REPO_DIR, "Data", "Processed", "regional_intent_dataset.csv")
ARTIFACTS_DIR = os.path.join(SCRIPT_DIR, "artifacts")

REGIONAL_FILLER_WORDS = set(DIALECT_STOPWORDS) | {
    "डॉक्टर", "साब", "साहब", "सहाब", "साप", "जी", "हाँ", "हा", "हां",
    "रियो", "रही", "रहे", "लागे", "लाग", "होवे", "आवे", "जावे", "पड़े",
    "थाने", "महाने", "म्हाने", "थारो", "थारी", "मारो", "मारी", "मने", "मन",
}

TARGET_CANDIDATE_COLS = ["verified_disease_label", "intent_label", "disease", "disease_label", "diagnosis", "label"]


def find_target_column(df: pd.DataFrame):
    """Return the first matching disease label column if present."""
    for col in TARGET_CANDIDATE_COLS:
        if col in df.columns:
            return col
    return None


def build_regional_feature_text(df: pd.DataFrame, include_severity: bool = False, strip_fillers: bool = True) -> pd.Series:
    """Combine normalized Hadoti/Marwari transcript with extracted clinical features."""
    transcript = (
        df["normalized_transcript"].fillna("").astype(str)
        if "normalized_transcript" in df.columns
        else (df["raw_transcript"].fillna("").astype(str) if "raw_transcript" in df.columns else pd.Series("", index=df.index))
    )
    if strip_fillers:
        transcript = transcript.apply(
            lambda t: " ".join(w for w in str(t).split() if w.strip("।,.?!- ") not in REGIONAL_FILLER_WORDS)
        )
    symptoms = df["extracted_symptoms"].fillna("").astype(str).str.replace(";", " ", regex=False)
    body_parts = (
        df["affected_body_parts"].fillna("").astype(str).str.replace(";", " ", regex=False)
        if "affected_body_parts" in df.columns
        else pd.Series("", index=df.index)
    )
    severity = df["severity_level"].fillna("").astype(str) if (include_severity and "severity_level" in df.columns) else ""
    # Repeat standardized clinical entities once to balance Devanagari subword volume
    combined = (transcript + " " + symptoms + " " + symptoms + " " + body_parts + " " + severity)
    return combined.str.replace(r"\s+", " ", regex=True).str.strip()


def load_public_dataset(data_path: str) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
    """Load, audit, and deduplicate Dataset A (Public Medical Dataset)."""
    df = pd.read_csv(data_path)
    total_rows = len(df)
    target_col = find_target_column(df)
    if target_col is None or "text" not in df.columns:
        raise ValueError(
            f"Public dataset must contain 'text' and a disease label column ({TARGET_CANDIDATE_COLS}). "
            f"Found: {list(df.columns)}"
        )

    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df[target_col] = df[target_col].fillna("").astype(str).str.strip()
    df = df[(df["text"] != "") & (df[target_col] != "")].copy()

    dup_count = int(df["text"].duplicated().sum())
    df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    df["feature_text"] = df["text"]

    audit_info = {
        "dataset_mode": "public",
        "data_path": data_path,
        "total_rows": total_rows,
        "duplicates_removed": dup_count,
        "usable_rows": len(df),
        "n_classes": int(df[target_col].nunique()),
    }
    return df, target_col, audit_info


def load_regional_dataset(data_path: str) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
    """Load Dataset B (Hadoti/Marwari) and filter strictly to medically verified records."""
    df = pd.read_csv(data_path)
    total_rows = len(df)

    if "raw_transcript" in df.columns:
        dup_count = int(df["raw_transcript"].duplicated().sum())
        df = df.drop_duplicates(subset=["raw_transcript"], keep="first").copy()
    else:
        dup_count = int(df.duplicated().sum())
        df = df.drop_duplicates().copy()

    if "extracted_symptoms" not in df.columns:
        raise ValueError("Required column 'extracted_symptoms' not found in regional dataset.")

    target_col = find_target_column(df)
    if target_col is None:
        raise ValueError(
            "No disease label column found in regional dataset. "
            f"Expected one of {TARGET_CANDIDATE_COLS}, found {list(df.columns)}."
        )

    status_series = (
        df["label_status"].fillna("unlabeled").astype(str).str.strip().str.lower()
        if "label_status" in df.columns
        else pd.Series(["unlabeled"] * len(df), index=df.index)
    )
    status_counts = status_series.value_counts().to_dict()

    has_label = df[target_col].notna() & (df[target_col].astype(str).str.strip() != "")
    has_symptoms = df["extracted_symptoms"].notna() & (df["extracted_symptoms"].astype(str).str.strip() != "")
    verified_mask = (status_series == "verified") & has_label if "label_status" in df.columns else has_label

    verified_df = df[verified_mask].copy()
    if len(verified_df) > 0:
        verified_df["feature_text"] = build_regional_feature_text(verified_df)
        verified_df = verified_df[verified_df["feature_text"] != ""].copy()

    # Drop singleton classes (< 2 samples) transparently so stratified split & CV remain valid
    singleton_classes = {}
    if len(verified_df) > 0:
        counts = verified_df[target_col].astype(str).value_counts()
        singletons = counts[counts < 2]
        if len(singletons) > 0:
            singleton_classes = singletons.to_dict()
            verified_df = verified_df[~verified_df[target_col].astype(str).isin(singletons.index)].copy()

    audit_info = {
        "dataset_mode": "regional",
        "data_path": data_path,
        "total_rows": total_rows,
        "duplicates_removed": dup_count,
        "unique_rows": len(df),
        "rows_with_symptoms": int(has_symptoms.sum()),
        "status_counts": status_counts,
        "excluded_singleton_classes": singleton_classes,
        "usable_rows": len(verified_df),
    }

    if len(verified_df) == 0:
        raise ValueError(
            "No medically verified disease labels are available in Dataset B (usable_rows = 0). "
            "Populate 'verified_disease_label' and set label_status='verified' in "
            "Data/Processed/disease_annotation_template.csv before regional supervised training."
        )

    return verified_df, target_col, audit_info


def load_intent_dataset(data_path: str) -> Tuple[pd.DataFrame, str, Dict[str, Any]]:
    """Load Stage-1 Medical vs Normal_Conversation regional dataset (all 172 rows)."""
    df = pd.read_csv(data_path)
    total_rows = len(df)
    if "intent_label" not in df.columns:
        raise ValueError(f"Expected 'intent_label' column in {data_path}, found {list(df.columns)}")

    df["feature_text"] = build_regional_feature_text(df, include_severity=False, strip_fillers=False)
    df = df[(df["feature_text"] != "") & df["intent_label"].notna()].copy()

    audit_info = {
        "dataset_mode": "intent",
        "data_path": data_path,
        "total_rows": total_rows,
        "usable_rows": len(df),
        "class_distribution": df["intent_label"].value_counts().to_dict(),
    }
    return df, "intent_label", audit_info


def get_candidate_models(
    random_state: int = 42, dataset_mode: str = "public"
) -> List[Tuple[str, Any, Any]]:
    """Return the 4 Scikit-learn algorithms and hyperparameter grids for GridSearchCV."""
    if dataset_mode == "public":
        tfidf_grid = [
            {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "tfidf__min_df": [1, 2],
            }
        ]
    else:
        # FeatureUnion (word + char_wb) combines exact symptom tags with Devanagari subword robustness
        tfidf_grid = [
            {
                "tfidf__word__ngram_range": [(1, 1), (1, 2)],
                "tfidf__char__min_df": [1, 2],
            }
        ]

    def expand_grid(clf_params: Dict[str, List[Any]]) -> List[Dict[str, List[Any]]]:
        return [{**tg, **clf_params} for tg in tfidf_grid]

    return [
        (
            "LogisticRegression",
            LogisticRegression(max_iter=1500, solver="lbfgs", random_state=random_state),
            expand_grid({"clf__C": [1.0, 5.0, 10.0], "clf__class_weight": ["balanced", None]}),
        ),
        (
            "RandomForest",
            RandomForestClassifier(random_state=random_state),
            expand_grid(
                {
                    "clf__n_estimators": [150, 250],
                    "clf__max_depth": [None, 25],
                    "clf__min_samples_split": [2, 5],
                    "clf__class_weight": ["balanced"],
                }
            ),
        ),
        (
            "SVM",
            SVC(probability=True, random_state=random_state),
            expand_grid(
                {
                    "clf__kernel": ["linear", "rbf"],
                    "clf__C": [1.0, 5.0, 10.0],
                    "clf__gamma": ["scale"],
                    "clf__class_weight": ["balanced"],
                }
            ),
        ),
        (
            "MultinomialNB",
            MultinomialNB(),
            expand_grid({"clf__alpha": [0.05, 0.1, 0.5, 1.0]}),
        ),
    ]


def train_disease_model(
    data_path: str = None,
    dataset_mode: str = "public",
    artifacts_dir: str = ARTIFACTS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train, tune, compare, and evaluate 4 Scikit-learn classifiers using leak-free
    Pipelines and StratifiedKFold GridSearchCV on the training split only.
    """
    if data_path is None:
        if dataset_mode == "public":
            data_path = DEFAULT_PUBLIC_PATH
        elif dataset_mode == "regional":
            data_path = DEFAULT_REGIONAL_PATH
        else:
            data_path = DEFAULT_INTENT_PATH

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    if dataset_mode == "public":
        clean_df, target_col, audit_info = load_public_dataset(data_path)
    elif dataset_mode == "regional":
        clean_df, target_col, audit_info = load_regional_dataset(data_path)
    elif dataset_mode == "intent":
        clean_df, target_col, audit_info = load_intent_dataset(data_path)
    else:
        raise ValueError(f"Unsupported dataset_mode: {dataset_mode}. Use 'public', 'regional', or 'intent'.")

    print("=" * 70)
    print(f"SPRINT 5: DISEASE PREDICTION TRAINING ({dataset_mode.upper()} DATASET)")
    print("=" * 70)
    for k, v in audit_info.items():
        print(f"  {k:<22}: {v}")

    class_counts = clean_df[target_col].astype(str).value_counts()
    if len(class_counts) < 2:
        raise ValueError("Need at least 2 distinct disease classes to train a classifier.")

    min_class_count = int(class_counts.min())
    if len(clean_df) < 10 or min_class_count < 2:
        raise ValueError(
            f"Insufficient samples for stratified train/test split "
            f"(usable={len(clean_df)}, min_samples_per_class={min_class_count})."
        )

    X = clean_df["feature_text"]
    y = clean_df[target_col].astype(str)

    n_classes = len(class_counts)
    effective_test_size = max(test_size, n_classes / len(clean_df))
    if effective_test_size >= 0.5:
        effective_test_size = 0.3

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=effective_test_size, random_state=random_state, stratify=y
    )
    print(f"\nTrain split size: {len(X_train)} | Held-out test split size: {len(X_test)}")

    train_min_count = int(y_train.value_counts().min())
    cv_splits = min(5, train_min_count)

    candidates = get_candidate_models(random_state=random_state, dataset_mode=dataset_mode)
    cv_comparison = []
    best_model_name = None
    best_pipeline = None
    best_cv_macro_f1 = -1.0
    best_params = {}

    print("\n" + "=" * 70)
    print(f"MODEL COMPARISON (StratifiedKFold CV splits = {cv_splits}, scoring = f1_macro)")
    print("=" * 70)

    stop_words = "english" if dataset_mode == "public" else None

    for model_name, estimator, param_grid in candidates:
        if dataset_mode == "public":
            vectorizer_step = TfidfVectorizer(lowercase=True, stop_words=stop_words, sublinear_tf=True)
        else:
            vectorizer_step = FeatureUnion(
                [
                    ("word", TfidfVectorizer(analyzer="word", lowercase=True, sublinear_tf=True)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)),
                ]
            )

        pipeline = Pipeline(
            [
                ("tfidf", vectorizer_step),
                ("clf", estimator),
            ]
        )

        if cv_splits >= 2:
            cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
            search = GridSearchCV(
                pipeline,
                param_grid=param_grid,
                cv=cv,
                scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
                refit="f1_macro",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            fitted_pipe = search.best_estimator_
            cv_macro_f1 = float(search.best_score_)
            best_idx = int(search.best_index_)
            cv_accuracy = float(search.cv_results_["mean_test_accuracy"][best_idx])
            params = search.best_params_
        else:
            pipeline.fit(X_train, y_train)
            fitted_pipe = pipeline
            cv_macro_f1 = float("nan")
            cv_accuracy = float("nan")
            params = {"note": "no CV due to <2 train samples in smallest class"}

        cv_comparison.append(
            {
                "model": model_name,
                "cv_macro_f1": round(cv_macro_f1, 4) if pd.notna(cv_macro_f1) else None,
                "cv_accuracy": round(cv_accuracy, 4) if pd.notna(cv_accuracy) else None,
                "best_params": params,
            }
        )
        print(
            f"  {model_name:<20} | CV Macro F1: {cv_macro_f1:.4f} | CV Acc: {cv_accuracy:.4f} | Params: {params}",
            flush=True,
        )

        score_for_selection = cv_macro_f1 if pd.notna(cv_macro_f1) else 0.0
        if best_pipeline is None or score_for_selection > best_cv_macro_f1:
            best_cv_macro_f1 = score_for_selection
            best_model_name = model_name
            best_pipeline = fitted_pipe
            best_params = params

    # Evaluate ONLY the selected best pipeline once on the untouched held-out test set
    y_pred = best_pipeline.predict(X_test)
    labels = sorted(y.unique())

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    precision_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    recall_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cls_report = classification_report(y_test, y_pred, zero_division=0)

    print("\n" + "=" * 70)
    print(f"FINAL EVALUATION ON HELD-OUT TEST SET ({best_model_name})")
    print("=" * 70)
    print(f"  Accuracy           : {accuracy:.4f}")
    print(f"  Precision (Macro)  : {precision_macro:.4f}")
    print(f"  Precision (Weighted): {precision_weighted:.4f}")
    print(f"  Recall (Macro)     : {recall_macro:.4f}")
    print(f"  Recall (Weighted)  : {recall_weighted:.4f}")
    print(f"  Macro F1-Score     : {macro_f1:.4f}")
    print(f"  Weighted F1-Score  : {weighted_f1:.4f}")
    print("\nClassification Report:")
    print(cls_report)
    print(f"Confusion Matrix ({len(labels)} classes):")
    print(cm)

    os.makedirs(artifacts_dir, exist_ok=True)
    if dataset_mode == "public":
        pipeline_path = os.path.join(artifacts_dir, "best_disease_pipeline.joblib")
        meta_path = os.path.join(artifacts_dir, "model_metadata.json")
    elif dataset_mode == "regional":
        pipeline_path = os.path.join(artifacts_dir, "regional_disease_pipeline.joblib")
        meta_path = os.path.join(artifacts_dir, "regional_model_metadata.json")
    else:
        pipeline_path = os.path.join(artifacts_dir, "regional_intent_pipeline.joblib")
        meta_path = os.path.join(artifacts_dir, "regional_intent_metadata.json")

    joblib.dump(best_pipeline, pipeline_path)

    metadata = {
        "dataset_mode": dataset_mode,
        "dataset_source": "Symptom2Disease (CC0 Public Domain)" if dataset_mode == "public" else "Regional Dataset B (Verified)",
        "best_model": best_model_name,
        "best_params": best_params,
        "cv_splits": cv_splits,
        "cv_macro_f1": round(best_cv_macro_f1, 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "test_metrics": {
            "accuracy": round(accuracy, 4),
            "precision_macro": round(precision_macro, 4),
            "precision_weighted": round(precision_weighted, 4),
            "recall_macro": round(recall_macro, 4),
            "recall_weighted": round(recall_weighted, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
        },
        "classes": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "candidate_comparison": cv_comparison,
        "audit_info": audit_info,
        "disclaimer": "Preliminary ML prediction only — not a medical diagnosis.",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nSaved pipeline : {pipeline_path}")
    print(f"Saved metadata : {meta_path}")

    return metadata


def main():
    parser = argparse.ArgumentParser(description="Train Sprint 5 Disease Prediction Model")
    parser.add_argument(
        "--dataset-mode",
        choices=["public", "regional", "intent"],
        default="public",
        help="Train on Dataset A ('public'), verified Dataset B ('regional'), or Stage-1 Medical vs Normal ('intent')",
    )
    parser.add_argument("--data", default=None, help="Optional custom dataset CSV path")
    parser.add_argument("--artifacts-dir", default=ARTIFACTS_DIR, help="Directory to save artifacts")
    args = parser.parse_args()

    try:
        train_disease_model(
            data_path=args.data,
            dataset_mode=args.dataset_mode,
            artifacts_dir=args.artifacts_dir,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[TRAINING BLOCKED] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
