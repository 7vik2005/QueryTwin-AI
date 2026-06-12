"""
train.py

Model training pipeline for QueryTwin AI.

Capabilities
------------
- Load & clean dataset
- Generate handcrafted (22) + frequency (3) + TF-IDF features
- Train XGBoost with configurable hyper-parameters
- Stratified K-Fold cross-validation
- Bayesian hyper-parameter optimisation via Optuna
- Comprehensive evaluation & report generation
- SHAP explainability artifacts
- Artifact persistence (model, TF-IDF vectoriser, metrics)
"""

import json
import time
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split,
)
from tqdm.auto import tqdm
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    CV_FOLDS,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    METRICS_PLOT_PATH,
    MODEL_PATH,
    OPTUNA_N_TRIALS,
    OPTUNA_TIMEOUT,
    QUESTION_COUNTS_PATH,
    RANDOM_STATE,
    ROC_CURVE_PATH,
    TEST_SIZE,
    TFIDF_MAX_FEATURES,
    TFIDF_PATH,
    TRAINING_CONFIG_PATH,
    XGBOOST_PARAMS,
)
from src.data_loader import DataLoader
from src.feature_engineering import (
    HANDCRAFTED_FEATURE_NAMES,
    FREQUENCY_FEATURE_NAMES,
    FeatureEngineer,
)
from src.logger import get_logger

logger = get_logger(__name__)
tqdm.pandas()


# ============================================================
# TRAINING PIPELINE
# ============================================================

class ModelTrainer:
    """
    End-to-end training orchestrator.

    Usage::

        trainer = ModelTrainer()
        trainer.run_training_pipeline()
    """

    def __init__(self):
        self.loader = DataLoader()
        self.feature_engineer = FeatureEngineer()

        self.tfidf = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            stop_words="english",
        )

        self.model = XGBClassifier(**XGBOOST_PARAMS)
        self.question_counts: Dict[str, int] = {}

    # --------------------------------------------------------
    # DATASET
    # --------------------------------------------------------

    def load_dataset(self) -> pd.DataFrame:
        return self.loader.load_and_clean()

    @staticmethod
    def get_target(df: pd.DataFrame) -> pd.Series:
        return df["is_duplicate"]

    # --------------------------------------------------------
    # HANDCRAFTED FEATURES
    # --------------------------------------------------------

    def generate_handcrafted_features(
        self, df: pd.DataFrame
    ) -> np.ndarray:
        logger.info("Generating handcrafted features …")
        features = np.vstack(
            df.progress_apply(
                lambda r: self.feature_engineer.create_feature_vector(
                    r["question1"], r["question2"]
                ),
                axis=1,
            )
        )
        logger.info("Handcrafted feature shape: %s", features.shape)
        return features

    # --------------------------------------------------------
    # FREQUENCY FEATURES
    # --------------------------------------------------------

    def generate_frequency_features(
        self, df: pd.DataFrame
    ) -> np.ndarray:
        logger.info("Generating frequency features …")
        counts = pd.Series(
            pd.concat([df["question1"], df["question2"]])
        ).value_counts()
        self.question_counts = counts.to_dict()

        q1_freq = df["question1"].map(counts).values
        q2_freq = df["question2"].map(counts).values
        total_freq = q1_freq + q2_freq

        freq = np.column_stack([q1_freq, q2_freq, total_freq])
        logger.info("Frequency feature shape: %s", freq.shape)
        return freq

    # --------------------------------------------------------
    # TF-IDF FEATURES
    # --------------------------------------------------------

    def generate_tfidf_features(
        self, df: pd.DataFrame
    ) -> Tuple[csr_matrix, csr_matrix]:
        logger.info("Generating TF-IDF features …")
        corpus = pd.concat(
            [df["question1"], df["question2"]]
        ).astype(str)
        self.tfidf.fit(corpus)

        q1_tfidf = self.tfidf.transform(df["question1"].astype(str))
        q2_tfidf = self.tfidf.transform(df["question2"].astype(str))
        logger.info("TF-IDF shape: Q1=%s  Q2=%s", q1_tfidf.shape, q2_tfidf.shape)
        return q1_tfidf, q2_tfidf

    # --------------------------------------------------------
    # COMBINED FEATURE MATRIX
    # --------------------------------------------------------

    def create_training_matrix(
        self, df: pd.DataFrame
    ) -> csr_matrix:
        hc = self.generate_handcrafted_features(df)
        freq = self.generate_frequency_features(df)
        q1_tfidf, q2_tfidf = self.generate_tfidf_features(df)

        dense = np.hstack([hc, freq])
        X = hstack([csr_matrix(dense), q1_tfidf, q2_tfidf])
        logger.info("Final feature matrix: %s", X.shape)
        return csr_matrix(X)

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    def split_data(self, X, y):
        return train_test_split(
            X, y,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )

    # --------------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------------

    def train_model(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training XGBoost …")
        t0 = time.time()

        fit_params: Dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["verbose"] = False

        self.model.fit(X_train, y_train, **fit_params)

        elapsed = round(time.time() - t0, 1)
        logger.info("Training complete in %s s", elapsed)
        return self.model

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    def evaluate_model(self, X_test, y_test) -> Dict[str, float]:
        from src.evaluate import Evaluator

        evaluator = Evaluator(self.model)
        metrics = evaluator.full_evaluation(
            X_test, y_test,
            feature_names=self._all_feature_names(),
        )
        return metrics

    # --------------------------------------------------------
    # STRATIFIED K-FOLD CROSS-VALIDATION
    # --------------------------------------------------------

    def cross_validate(self, X, y) -> Dict[str, float]:
        """
        Run stratified K-fold CV and return averaged metrics.
        """
        from sklearn.metrics import (
            accuracy_score, f1_score, roc_auc_score,
        )

        skf = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        fold_metrics = []
        logger.info("Running %d-fold cross-validation …", CV_FOLDS)

        for fold, (train_idx, val_idx) in enumerate(
            skf.split(X, y), start=1
        ):
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

            fold_model = XGBClassifier(**XGBOOST_PARAMS)
            fold_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

            preds = fold_model.predict(X_va)
            probs = fold_model.predict_proba(X_va)[:, 1]

            m = {
                "accuracy": accuracy_score(y_va, preds),
                "f1_score": f1_score(y_va, preds),
                "roc_auc": roc_auc_score(y_va, probs),
            }
            fold_metrics.append(m)
            logger.info(
                "Fold %d — Acc=%.4f  F1=%.4f  AUC=%.4f",
                fold, m["accuracy"], m["f1_score"], m["roc_auc"],
            )

        avg = {
            k: round(np.mean([fm[k] for fm in fold_metrics]), 4)
            for k in fold_metrics[0]
        }
        logger.info("CV Average — Acc=%.4f  F1=%.4f  AUC=%.4f",
                     avg["accuracy"], avg["f1_score"], avg["roc_auc"])
        return avg

    # --------------------------------------------------------
    # OPTUNA HYPER-PARAMETER SEARCH
    # --------------------------------------------------------

    def hyperparameter_search(self, X_train, y_train, X_val, y_val):
        """
        Bayesian HPO with Optuna.  Returns the best params dict.
        """
        import optuna
        from sklearn.metrics import roc_auc_score

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        logger.info("Starting Optuna search (%d trials) …", OPTUNA_N_TRIALS)

        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "gamma": trial.suggest_float("gamma", 0.0, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "random_state": RANDOM_STATE,
                "eval_metric": "logloss",
                "n_jobs": -1,
            }

            clf = XGBClassifier(**params)
            clf.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            probs = clf.predict_proba(X_val)[:, 1]
            return roc_auc_score(y_val, probs)

        study = optuna.create_study(direction="maximize")
        study.optimize(
            objective,
            n_trials=OPTUNA_N_TRIALS,
            timeout=OPTUNA_TIMEOUT,
        )

        best = study.best_params
        logger.info("Best trial AUC: %.4f", study.best_value)
        logger.info("Best params: %s", best)
        return best

    # --------------------------------------------------------
    # SAVE ARTIFACTS
    # --------------------------------------------------------

    def save_model(self):
        joblib.dump(self.model, MODEL_PATH)
        logger.info("Model saved → %s", MODEL_PATH)

        joblib.dump(self.question_counts, QUESTION_COUNTS_PATH)
        logger.info("Question counts saved → %s", QUESTION_COUNTS_PATH)

    def save_tfidf(self):
        joblib.dump(self.tfidf, TFIDF_PATH)
        logger.info("TF-IDF vectoriser saved → %s", TFIDF_PATH)

    def save_metrics(self, metrics: Dict[str, float]):
        clean = {k: float(v) for k, v in metrics.items()}
        with open(METRICS_PATH, "w") as f:
            json.dump(clean, f, indent=4)
        logger.info("Metrics saved → %s", METRICS_PATH)

    def save_training_config(self, elapsed: float):
        config = {
            "version": "2.0.0",
            "xgboost_params": XGBOOST_PARAMS,
            "tfidf_max_features": TFIDF_MAX_FEATURES,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
            "training_time_seconds": round(elapsed, 1),
            "n_handcrafted_features": 22,
            "n_frequency_features": 3,
        }
        with open(TRAINING_CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=4)
        logger.info("Training config saved → %s", TRAINING_CONFIG_PATH)

    # --------------------------------------------------------
    # UTILS
    # --------------------------------------------------------

    def _all_feature_names(self):
        """Ordered names for the first 25 dense features."""
        return list(HANDCRAFTED_FEATURE_NAMES) + list(FREQUENCY_FEATURE_NAMES)

    # --------------------------------------------------------
    # MAIN PIPELINE
    # --------------------------------------------------------

    def run_training_pipeline(self):
        """Load → featurise → split → train → evaluate → save."""
        t_start = time.time()

        df = self.load_dataset()
        logger.info("Dataset shape: %s", df.shape)

        X = self.create_training_matrix(df)
        y = self.get_target(df)

        X_train, X_test, y_train, y_test = self.split_data(X, y)
        logger.info("Train=%s  Test=%s", X_train.shape, X_test.shape)

        self.train_model(X_train, y_train, X_test, y_test)

        metrics = self.evaluate_model(X_test, y_test)

        self.save_model()
        self.save_tfidf()
        self.save_metrics(metrics)

        elapsed = time.time() - t_start
        self.save_training_config(elapsed)

        logger.info(
            "Pipeline complete in %.1f s", elapsed
        )


# ============================================================
# CLI ENTRY POINT
# ============================================================

def main():
    trainer = ModelTrainer()
    trainer.run_training_pipeline()


if __name__ == "__main__":
    main()
