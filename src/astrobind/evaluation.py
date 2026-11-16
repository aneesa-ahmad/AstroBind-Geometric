"""Evaluation, all of it by leave-one-group-out cross-validation.

Every result in the paper comes from the same protocol: each cross-validation
group is held out in turn, the model is trained on the rest, and the pooled
predictions are scored. There is no separate held-out split.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .models import SEED, xgboost

TARGET = "target_kcal"
K_PER_KCAL = 500.0


def _fit_predict(model, train, test, columns):
    scaler = StandardScaler()
    model.fit(scaler.fit_transform(train[columns].values), train[TARGET].values)
    return model.predict(scaler.transform(test[columns].values))


def metrics(actual, predicted):
    """R squared, RMSE and MAE, the errors in kelvin."""
    return {
        "R2": r2_score(actual, predicted),
        "RMSE_K": float(np.sqrt(mean_squared_error(actual, predicted)) * K_PER_KCAL),
        "MAE_K": float(mean_absolute_error(actual, predicted) * K_PER_KCAL),
        "n": len(actual),
    }


def leave_one_group_out(table, columns, model_factory=xgboost):
    """Pooled out-of-fold predictions."""
    predictions = pd.Series(index=table.index, dtype=float)
    for group in sorted(table.group.unique()):
        held = table.group == group
        predictions[held] = _fit_predict(
            model_factory(), table[~held], table[held], columns
        )
    out = table[
        ["structure_id", "species", "group", "file_label", TARGET, "is_radical"]
    ].copy()
    out["predicted_kcal"] = predictions.values
    return out


def _grouped(predictions, key):
    rows = []
    for value, group in predictions.groupby(key):
        row = metrics(group[TARGET], group.predicted_kcal)
        row[key] = value
        rows.append(row)
    return pd.DataFrame(rows).set_index(key)


def per_species(predictions):
    return _grouped(predictions, "species").sort_values("R2", ascending=False)


def per_group(predictions):
    return _grouped(predictions, "group")


def radical_withholding(table, columns):
    """Fold by fold, train on the non-radicals of the other groups and predict the radicals."""
    predictions = []
    for group in sorted(table.group.unique()):
        held = table.group == group
        train = table[~held & ~table.is_radical]
        test = table[held & table.is_radical]
        if len(test) == 0 or len(train) == 0:
            continue
        values = _fit_predict(xgboost(), train, test, columns)
        part = test[["structure_id", "species", "group", TARGET]].copy()
        part["predicted_kcal"] = values
        predictions.append(part)
    out = pd.concat(predictions, ignore_index=True)
    identity = [c for c in columns if c.startswith("adsorbate_")]
    radical_columns = [
        c
        for c in identity
        if c.split("adsorbate_")[1] in set(table.loc[table.is_radical, "species"])
    ]
    all_zero = bool((table.loc[~table.is_radical, radical_columns].sum() == 0).all())
    return out, all_zero


def bootstrap_uncertainty(table, columns, n_models=25, seed=SEED):
    """Resample the training groups within each fold and record the spread."""
    rng = np.random.RandomState(seed)
    parts = []
    for group in sorted(table.group.unique()):
        held = table.group == group
        train, test = table[~held], table[held]
        groups = sorted(train.group.unique())
        draws = np.zeros((n_models, len(test)))
        for i in range(n_models):
            chosen = rng.choice(groups, size=len(groups), replace=True)
            sample = pd.concat([train[train.group == g] for g in chosen])
            draws[i] = _fit_predict(xgboost(), sample, test, columns)
        part = test[["structure_id", "species", "group", TARGET]].copy()
        part["ensemble_mean_K"] = -draws.mean(axis=0) * K_PER_KCAL
        part["ensemble_sd_K"] = draws.std(axis=0) * K_PER_KCAL
        part["actual_K"] = -test[TARGET].values * K_PER_KCAL
        part["abs_error_K"] = (part.actual_K - part.ensemble_mean_K).abs()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def learning_curve(table, columns, sizes, repeats=5, seed=SEED):
    """Pooled cross-validated performance against the number of groups used."""
    groups = sorted(table.group.unique())
    rows = []
    for size in sizes:
        if size >= len(groups):
            predictions = leave_one_group_out(table, columns)
            row = metrics(predictions[TARGET], predictions.predicted_kcal)
            rows.append(
                {
                    "n_groups": len(groups),
                    "R2_mean": row["R2"],
                    "R2_sd": 0.0,
                    "MAE_K_mean": row["MAE_K"],
                    "MAE_K_sd": 0.0,
                    "n_structures": row["n"],
                }
            )
            continue
        r2s, maes, counts = [], [], []
        for repeat in range(repeats):
            rng = np.random.RandomState(seed + repeat)
            subset = rng.choice(groups, size=size, replace=False)
            part = table[table.group.isin(subset)]
            predictions = leave_one_group_out(part, columns)
            row = metrics(predictions[TARGET], predictions.predicted_kcal)
            r2s.append(row["R2"])
            maes.append(row["MAE_K"])
            counts.append(row["n"])
        rows.append(
            {
                "n_groups": size,
                "R2_mean": np.mean(r2s),
                "R2_sd": np.std(r2s),
                "MAE_K_mean": np.mean(maes),
                "MAE_K_sd": np.std(maes),
                "n_structures": int(np.mean(counts)),
            }
        )
    return pd.DataFrame(rows)
