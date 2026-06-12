"""
evaluate.py

Comprehensive model evaluation suite for QueryTwin AI.

Generates all performance metrics and visualisations:

    • Confusion matrix heat-map
    • ROC curve with AUC
    • Precision-Recall curve
    • Calibration (reliability) diagram
    • Threshold analysis
    • Feature importance (top-20, named)
    • Metrics bar chart
    • Classification report (text)
"""

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")          # non-interactive back-end (safe for servers)

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    CALIBRATION_CURVE_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PLOT_PATH,
    PR_CURVE_PATH,
    ROC_CURVE_PATH,
    THRESHOLD_ANALYSIS_PATH,
    TFIDF_MAX_FEATURES,
)
from src.logger import get_logger

logger = get_logger(__name__)

# ============================================================
# PLOT STYLE
# ============================================================

plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#0e1117",
    "axes.edgecolor": "#333",
    "axes.labelcolor": "#ccc",
    "text.color": "#ccc",
    "xtick.color": "#aaa",
    "ytick.color": "#aaa",
    "grid.color": "#222",
    "font.size": 11,
})

ACCENT = "#00d2ff"
ACCENT2 = "#e94560"


# ============================================================
# EVALUATOR
# ============================================================

class Evaluator:
    """
    Stateless evaluator — receives a trained model at init
    and generates all reports from ``(X_test, y_test)`` data.
    """

    def __init__(self, model):
        self.model = model

    # --------------------------------------------------------
    # CORE METRICS
    # --------------------------------------------------------

    def compute_metrics(self, y_true, y_pred, y_prob) -> Dict[str, float]:
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1_score": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob),
        }
        logger.info("=" * 55)
        logger.info("MODEL METRICS")
        logger.info("=" * 55)
        for name, val in metrics.items():
            logger.info("  %-15s : %.4f", name, val)
        return metrics

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    def plot_confusion_matrix(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(7, 5.5))
        sns.heatmap(
            cm, annot=True, fmt=",d", cmap="Blues",
            xticklabels=["Not Duplicate", "Duplicate"],
            yticklabels=["Not Duplicate", "Duplicate"],
            linewidths=0.5, ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(CONFUSION_MATRIX_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Confusion matrix → %s", CONFUSION_MATRIX_PATH)

    # --------------------------------------------------------
    # ROC CURVE
    # --------------------------------------------------------

    def plot_roc_curve(self, y_true, y_prob):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)

        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.plot(fpr, tpr, color=ACCENT, linewidth=2.2,
                label=f"AUC = {auc_val:.4f}")
        ax.plot([0, 1], [0, 1], ls="--", color="#555", linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(ROC_CURVE_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("ROC curve → %s", ROC_CURVE_PATH)

    # --------------------------------------------------------
    # PRECISION-RECALL CURVE
    # --------------------------------------------------------

    def plot_precision_recall_curve(self, y_true, y_prob):
        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(rec, prec)

        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.plot(rec, prec, color=ACCENT2, linewidth=2.2,
                label=f"PR-AUC = {pr_auc:.4f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(PR_CURVE_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("PR curve → %s", PR_CURVE_PATH)

    # --------------------------------------------------------
    # CALIBRATION CURVE
    # --------------------------------------------------------

    def plot_calibration_curve(self, y_true, y_prob):
        frac_pos, mean_pred = calibration_curve(
            y_true, y_prob, n_bins=10
        )
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ax.plot(mean_pred, frac_pos, "s-", color=ACCENT, linewidth=2,
                label="XGBoost")
        ax.plot([0, 1], [0, 1], ls="--", color="#555", linewidth=1,
                label="Perfectly calibrated")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title("Calibration Curve", fontsize=14, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(CALIBRATION_CURVE_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Calibration curve → %s", CALIBRATION_CURVE_PATH)

    # --------------------------------------------------------
    # THRESHOLD ANALYSIS
    # --------------------------------------------------------

    def plot_threshold_analysis(self, y_true, y_prob):
        thresholds = np.linspace(0.1, 0.9, 17)
        accs, precs, recs, f1s = [], [], [], []

        for t in thresholds:
            preds = (y_prob >= t).astype(int)
            accs.append(accuracy_score(y_true, preds))
            precs.append(precision_score(y_true, preds, zero_division=0))
            recs.append(recall_score(y_true, preds, zero_division=0))
            f1s.append(f1_score(y_true, preds, zero_division=0))

        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(thresholds, accs, "-o", label="Accuracy", markersize=4)
        ax.plot(thresholds, precs, "-s", label="Precision", markersize=4)
        ax.plot(thresholds, recs, "-^", label="Recall", markersize=4)
        ax.plot(thresholds, f1s, "-D", color=ACCENT, label="F1 Score",
                markersize=4, linewidth=2)
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("Score")
        ax.set_title("Threshold Analysis", fontsize=14, fontweight="bold")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(THRESHOLD_ANALYSIS_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Threshold analysis → %s", THRESHOLD_ANALYSIS_PATH)

    # --------------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    def plot_feature_importance(
        self, feature_names: Optional[List[str]] = None, top_n: int = 20
    ):
        importance = self.model.feature_importances_
        indices = np.argsort(importance)[-top_n:]

        # build labels
        if feature_names:
            labels = []
            for i in indices:
                if i < len(feature_names):
                    labels.append(feature_names[i])
                elif i < len(feature_names) + TFIDF_MAX_FEATURES:
                    labels.append(f"tfidf_q1[{i - len(feature_names)}]")
                else:
                    labels.append(f"tfidf_q2[{i - len(feature_names) - TFIDF_MAX_FEATURES}]")
        else:
            labels = [f"Feature {i}" for i in indices]

        fig, ax = plt.subplots(figsize=(10, 7))
        colours = [ACCENT if imp > np.median(importance[indices]) else "#3a7bd5"
                   for imp in importance[indices]]
        ax.barh(range(top_n), importance[indices], color=colours)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Importance")
        ax.set_title("Top 20 Feature Importances", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FEATURE_IMPORTANCE_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Feature importance → %s", FEATURE_IMPORTANCE_PATH)

    # --------------------------------------------------------
    # METRICS BAR CHART
    # --------------------------------------------------------

    def plot_metrics_bar(self, metrics: Dict[str, float]):
        names = list(metrics.keys())
        values = list(metrics.values())

        fig, ax = plt.subplots(figsize=(9, 5.5))
        bars = ax.bar(names, values, color=[
            "#00d2ff", "#3a7bd5", "#7b2ff7", "#e94560", "#f9c74f"
        ])
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{bar.get_height():.4f}",
                ha="center", fontsize=10, fontweight="bold",
            )
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Model Performance", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(METRICS_PLOT_PATH, dpi=200, bbox_inches="tight")
        plt.close(fig)
        logger.info("Metrics plot → %s", METRICS_PLOT_PATH)

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    def save_classification_report(self, y_true, y_pred):
        report = classification_report(
            y_true, y_pred,
            target_names=["Not Duplicate", "Duplicate"],
        )
        with open(CLASSIFICATION_REPORT_PATH, "w") as f:
            f.write(report)
        logger.info("Classification report → %s", CLASSIFICATION_REPORT_PATH)
        logger.info("\n%s", report)

    # --------------------------------------------------------
    # FULL EVALUATION
    # --------------------------------------------------------

    def full_evaluation(
        self,
        X_test,
        y_test,
        feature_names: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Generate every metric and plot in one call."""
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        metrics = self.compute_metrics(y_test, y_pred, y_prob)

        self.plot_confusion_matrix(y_test, y_pred)
        self.plot_roc_curve(y_test, y_prob)
        self.plot_precision_recall_curve(y_test, y_prob)
        self.plot_calibration_curve(y_test, y_prob)
        self.plot_threshold_analysis(y_test, y_prob)
        self.plot_feature_importance(feature_names)
        self.plot_metrics_bar(metrics)
        self.save_classification_report(y_test, y_pred)

        return metrics
