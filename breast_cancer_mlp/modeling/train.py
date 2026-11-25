from loguru import logger
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
import typer
import xgboost as xgb

from breast_cancer_mlp.config import RANDOM_SEED, REPORTS_DIR
from breast_cancer_mlp.split import column_groups, load_split

app = typer.Typer()

TARGETS = ["her2", "pgr", "er", "ki67", "grade"]
BINARY_TARGETS = ["her2", "pgr", "er", "ki67"]
GRADE_CLASSES = [1, 2, 3]
N_OUTPUTS = len(BINARY_TARGETS) + len(GRADE_CLASSES)
GRADE_SLICE = slice(len(BINARY_TARGETS), N_OUTPUTS)
MISSING = -1.0
METRICS_PATH = REPORTS_DIR / "pipeline_validation_metrics.csv"


def encode_labels(y: pd.DataFrame) -> np.ndarray:
    """Encode five targets for one multi-output model; -1 marks a missing label."""
    labels = np.full((len(y), N_OUTPUTS), MISSING, dtype=np.float32)
    for column, target in enumerate(BINARY_TARGETS):
        observed = y[target].notna().to_numpy()
        labels[observed, column] = y.loc[observed, target].astype(float).to_numpy()

    observed = y["grade"].notna().to_numpy()
    labels[observed, GRADE_SLICE] = 0.0
    for column, grade in enumerate(GRADE_CLASSES):
        labels[
            (y["grade"] == grade).fillna(False).to_numpy(),
            len(BINARY_TARGETS) + column,
        ] = 1.0
    return labels


def sigmoid(values: np.ndarray) -> np.ndarray:
    """Logistic probabilities used by the baseline notebook."""
    return 1.0 / (1.0 + np.exp(-values))


def softmax(values: np.ndarray) -> np.ndarray:
    """Softmax probabilities for the three grade classes."""
    exponentials = np.exp(values - values.max(axis=1, keepdims=True))
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def objective(predictions: np.ndarray, matrix: xgb.DMatrix) -> tuple[np.ndarray, np.ndarray]:
    """Masked binary logistic and grade softmax losses."""
    labels = matrix.get_label().reshape(predictions.shape)
    gradients = np.zeros_like(predictions)
    hessians = np.zeros_like(predictions)

    binary_probabilities = sigmoid(predictions[:, : len(BINARY_TARGETS)])
    gradients[:, : len(BINARY_TARGETS)] = binary_probabilities - labels[:, : len(BINARY_TARGETS)]
    hessians[:, : len(BINARY_TARGETS)] = np.maximum(
        binary_probabilities * (1.0 - binary_probabilities), 1e-6
    )

    grade_probabilities = softmax(predictions[:, GRADE_SLICE])
    gradients[:, GRADE_SLICE] = grade_probabilities - labels[:, GRADE_SLICE]
    hessians[:, GRADE_SLICE] = np.maximum(
        2.0 * grade_probabilities * (1.0 - grade_probabilities), 1e-6
    )

    missing = labels == MISSING
    gradients[missing] = 0.0
    hessians[missing] = 0.0
    return gradients, hessians


def validation_logloss(predictions: np.ndarray, matrix: xgb.DMatrix) -> tuple[str, float]:
    """Mean validation log loss across targets, ignoring missing labels."""
    labels = matrix.get_label().reshape(predictions.shape)
    epsilon = 1e-7
    losses = []

    binary_probabilities = np.clip(
        sigmoid(predictions[:, : len(BINARY_TARGETS)]), epsilon, 1.0 - epsilon
    )
    for column in range(len(BINARY_TARGETS)):
        target_labels = labels[:, column]
        observed = target_labels != MISSING
        losses.append(
            -np.mean(
                target_labels[observed] * np.log(binary_probabilities[observed, column])
                + (1.0 - target_labels[observed])
                * np.log(1.0 - binary_probabilities[observed, column])
            )
        )

    grade_probabilities = np.clip(softmax(predictions[:, GRADE_SLICE]), epsilon, 1.0)
    grade_labels = labels[:, GRADE_SLICE]
    observed = grade_labels[:, 0] != MISSING
    losses.append(
        -np.mean(np.sum(grade_labels[observed] * np.log(grade_probabilities[observed]), axis=1))
    )
    return "mean_logloss", float(np.mean(losses))


def predict_probabilities(booster: xgb.Booster, features: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return one probability array per target."""
    margins = booster.predict(xgb.DMatrix(features))
    probabilities = {
        target: sigmoid(margins[:, index]) for index, target in enumerate(BINARY_TARGETS)
    }
    probabilities["grade"] = softmax(margins[:, GRADE_SLICE])
    return probabilities


def evaluate(
    probabilities: dict[str, np.ndarray], labels: pd.DataFrame, seed: int, best_iteration: int
) -> pd.DataFrame:
    """Calculate validation metrics for each target with an observed label."""
    rows = []
    for target in TARGETS:
        observed = labels[target].notna().to_numpy()
        y_true = labels.loc[observed, target].astype(int).to_numpy()
        target_probabilities = probabilities[target][observed]

        if target == "grade":
            y_pred = np.asarray(GRADE_CLASSES)[target_probabilities.argmax(axis=1)]
            auc = roc_auc_score(y_true, target_probabilities, multi_class="ovr", average="macro")
            matrix = confusion_matrix(y_true, y_pred, labels=GRADE_CLASSES)
            true_positive = np.diag(matrix)
            false_negative = matrix.sum(axis=1) - true_positive
            false_positive = matrix.sum(axis=0) - true_positive
            true_negative = matrix.sum() - true_positive - false_negative - false_positive
            sensitivity = np.mean(true_positive / (true_positive + false_negative))
            specificity = np.mean(true_negative / (true_negative + false_positive))
        else:
            y_pred = (target_probabilities >= 0.5).astype(int)
            auc = roc_auc_score(y_true, target_probabilities)
            sensitivity = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
            specificity = recall_score(y_true, y_pred, pos_label=0, zero_division=0)

        rows.append(
            {
                "target": target,
                "n": int(observed.sum()),
                "roc_auc": auc,
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "macro_f1": f1_score(y_true, y_pred, average="macro"),
                "sensitivity": sensitivity,
                "specificity": specificity,
                "seed": seed,
                "best_iteration": best_iteration,
            }
        )
    return pd.DataFrame(rows)


@app.command()
def main(seed: int = RANDOM_SEED):
    """Train the non-deep baseline and save validation metrics; do not score the test set."""
    train, validation, _ = load_split()
    _, _, genes = column_groups(train)
    x_train = train[genes]
    x_validation = validation[genes]
    y_train = train[TARGETS]
    y_validation = validation[TARGETS]

    train_matrix = xgb.DMatrix(x_train, label=encode_labels(y_train))
    validation_matrix = xgb.DMatrix(x_validation, label=encode_labels(y_validation))
    params = {
        "tree_method": "hist",
        "multi_strategy": "multi_output_tree",
        "num_target": N_OUTPUTS,
        "base_score": 0.0,
        "disable_default_eval_metric": 1,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.3,
        "seed": seed,
    }
    booster = xgb.train(
        params,
        train_matrix,
        num_boost_round=1000,
        obj=objective,
        custom_metric=validation_logloss,
        evals=[(validation_matrix, "val")],
        early_stopping_rounds=50,
        verbose_eval=50,
    )

    metrics = evaluate(
        predict_probabilities(booster, x_validation),
        y_validation,
        seed,
        booster.best_iteration,
    )
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_PATH, index=False)
    logger.info(f"Validation metrics:\n{metrics.to_string(index=False)}")
    logger.success(f"Saved validation metrics to {METRICS_PATH}")


if __name__ == "__main__":
    app()
