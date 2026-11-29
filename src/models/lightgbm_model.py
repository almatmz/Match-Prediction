"""LightGBM tuning on one chronological block, calibration on a later block."""

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss


def train_classifier(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    x_tune: pd.DataFrame,
    y_tune: np.ndarray,
    x_calibrate: pd.DataFrame,
    y_calibrate: np.ndarray,
    trials: int = 40,
    method: str = "sigmoid",
    seed: int = 42,
) -> tuple:
    """The FrozenEstimator prevents CalibratedClassifierCV from refitting on validation."""
    for name, y in [("train", y_train), ("tune", y_tune), ("calibrate", y_calibrate)]:
        if set(y) != {0, 1, 2}:
            raise ValueError(f"{name} must contain all three outcomes")
    if method not in {"sigmoid", "isotonic"}:
        raise ValueError("Calibration method must be sigmoid or isotonic")
    fixed = dict(
        objective="multiclass",
        num_class=3,
        random_state=seed,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            n_estimators=800,
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            num_leaves=trial.suggest_int("num_leaves", 7, 47),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            min_child_samples=trial.suggest_int("min_child_samples", 25, 120),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1),
            reg_alpha=trial.suggest_float("reg_alpha", 0.001, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 0.1, 30, log=True),
        )
        estimator = LGBMClassifier(**fixed, **params)
        estimator.fit(
            x_train,
            y_train,
            eval_set=[(x_tune, y_tune)],
            eval_metric="multi_logloss",
            callbacks=[early_stopping(40, verbose=False)],
        )
        trial.set_user_attr("n_estimators", estimator.best_iteration_)
        return float(log_loss(y_tune, estimator.predict_proba(x_tune), labels=[0, 1, 2]))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials)
    best = LGBMClassifier(
        **fixed, **study.best_params, n_estimators=study.best_trial.user_attrs["n_estimators"]
    )
    best.fit(x_train, y_train)
    calibrated = CalibratedClassifierCV(FrozenEstimator(best), method=method)
    calibrated.fit(x_calibrate, y_calibrate)
    if list(calibrated.classes_) != [0, 1, 2]:
        raise RuntimeError("Class order must be H,D,A")
    return (
        best,
        calibrated,
        {
            "parameters": best.get_params(),
            "tune_log_loss": study.best_value,
            "trials": trials,
            "calibration_method": method,
            "history": [
                {
                    "trial": t.number,
                    "log_loss": t.value,
                    "parameters": t.params,
                    "n_estimators": t.user_attrs.get("n_estimators"),
                }
                for t in study.trials
                if t.value is not None
            ],
        },
    )
