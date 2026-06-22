"""Train and persist the V1 RandomForest market classifier."""

from __future__ import annotations

import logging
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_CSV_PATH,
    FEATURE_IMPORTANCE_PNG_PATH,
    HISTORICAL_DATA_PATH,
    LABEL_NAMES,
    MODEL_PATH,
    MODEL_COMPARISON_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_quality import validate_market_data
from src.feature_engineering import load_market_data, prepare_training_frame

logger = logging.getLogger(__name__)


def build_model(model_name: str = "random_forest") -> Pipeline:
    """Build a supported sklearn model pipeline."""
    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=16,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=0.05,
            random_state=RANDOM_STATE,
        ),
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }
    if model_name not in models:
        raise ValueError(f"Unsupported model '{model_name}'. Supported: {sorted(models)} or auto")

    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", models[model_name]),
        ]
    )


def select_best_model(X_train, y_train, X_test, y_test) -> tuple[str, Pipeline, pd.DataFrame]:
    """Train supported models and select the best validation performer."""
    model_names = ["random_forest", "extra_trees", "hist_gradient_boosting", "logistic_regression"]
    rows: list[dict] = []
    fitted_models: dict[str, Pipeline] = {}

    for model_name in model_names:
        model = build_model(model_name)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rows.append(
            {
                "model": model_name,
                "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
                "macro_f1": f1_score(y_test, predictions, average="macro", zero_division=0),
            }
        )
        fitted_models[model_name] = model

    results = pd.DataFrame(rows).sort_values(["balanced_accuracy", "macro_f1"], ascending=False)
    best_name = str(results.iloc[0]["model"])
    return best_name, fitted_models[best_name], results


def save_feature_importance(model: Pipeline, feature_columns: list[str]) -> None:
    """Save feature importance as CSV and PNG when supported by the model."""
    classifier = model.named_steps.get("classifier")
    importances = getattr(classifier, "feature_importances_", None)
    if importances is None and hasattr(classifier, "coef_"):
        coefficients = np.asarray(classifier.coef_)
        importances = np.abs(coefficients).mean(axis=0)

    if importances is None:
        logger.info("Model does not expose feature_importances_; skipping feature importance report.")
        return

    importance_df = pd.DataFrame({"feature": feature_columns, "importance": importances})
    importance_df = importance_df.sort_values("importance", ascending=False)

    FEATURE_IMPORTANCE_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(FEATURE_IMPORTANCE_CSV_PATH, index=False)

    top_features = importance_df.head(25).sort_values("importance")
    plt.figure(figsize=(10, 8))
    plt.barh(top_features["feature"], top_features["importance"])
    plt.title("Top XAUUSD Model Feature Importances")
    plt.tight_layout()
    plt.savefig(FEATURE_IMPORTANCE_PNG_PATH, dpi=150)
    plt.close()
    logger.info("Saved feature importance reports to %s and %s.", FEATURE_IMPORTANCE_CSV_PATH, FEATURE_IMPORTANCE_PNG_PATH)


def train_model(
    data_path: Path = HISTORICAL_DATA_PATH,
    model_path: Path = MODEL_PATH,
    model_name: str = "random_forest",
) -> dict:
    """Train RandomForestClassifier and save model bundle."""
    raw_df = load_market_data(data_path)
    quality_warnings = validate_market_data(raw_df)
    for warning in quality_warnings:
        logger.warning("Data quality warning: %s", warning)

    training_df = prepare_training_frame(raw_df)

    X = training_df[FEATURE_COLUMNS]
    y = training_df["label"].astype(int)

    if y.nunique() < 2:
        raise ValueError("Training labels contain fewer than two classes. Add more varied historical data.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        shuffle=False,
    )

    comparison_results = pd.DataFrame()
    selected_model_name = model_name
    if model_name == "auto":
        selected_model_name, model, comparison_results = select_best_model(X_train, y_train, X_test, y_test)
        logger.info("Auto-selected model: %s", selected_model_name)
        logger.info("Model comparison:\n%s", comparison_results.to_string(index=False))
        MODEL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
        comparison_results.to_csv(MODEL_COMPARISON_PATH, index=False)
    else:
        model = build_model(model_name)
        model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    balanced_accuracy = balanced_accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    report = classification_report(
        y_test,
        predictions,
        labels=sorted(LABEL_NAMES),
        target_names=[LABEL_NAMES[label] for label in sorted(LABEL_NAMES)],
        zero_division=0,
    )

    bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "label_names": LABEL_NAMES,
        "last_training_time": str(training_df["time"].max()),
        "training_rows": len(training_df),
        "quality_warnings": quality_warnings,
        "model_name": selected_model_name,
        "validation_balanced_accuracy": balanced_accuracy,
        "validation_macro_f1": macro_f1,
        "model_version": "smc_fundamental_mtf_v2",
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    save_feature_importance(model, FEATURE_COLUMNS)
    logger.info("Saved trained model to %s.", model_path)
    logger.info("Validation report:\n%s", report)

    return {
        "model_path": str(model_path),
        "training_rows": len(training_df),
        "test_rows": len(X_test),
        "model_name": selected_model_name,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "classification_report": report,
        "quality_warnings": quality_warnings,
        "model_comparison": comparison_results,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
    result = train_model()
    print(result["classification_report"])
