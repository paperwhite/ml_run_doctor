from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


ALIASES = {
    "step": ["epoch", "step", "global_step", "iteration", "iter"],
    "train_loss": ["train_loss", "training_loss", "loss_train"],
    "val_loss": ["val_loss", "validation_loss", "eval_loss", "loss_val"],
    "loss": ["loss"],
    "learning_rate": ["learning_rate", "lr"],
}


@dataclass
class Columns:
    step: str
    train_loss: str | None
    val_loss: str | None
    primary_metric: str | None


def _first_match(columns: list[str], aliases: list[str]) -> str | None:
    lookup = {column.lower(): column for column in columns}
    for alias in aliases:
        if alias in lookup:
            return lookup[alias]
    for column in columns:
        lowered = column.lower()
        if any(alias in lowered for alias in aliases):
            return column
    return None


def detect_columns(df: pd.DataFrame) -> Columns:
    numeric = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
    if not numeric:
        raise ValueError("The CSV must contain at least one numeric column.")

    step = _first_match(list(df.columns), ALIASES["step"]) or numeric[0]
    train_loss = _first_match(list(df.columns), ALIASES["train_loss"])
    val_loss = _first_match(list(df.columns), ALIASES["val_loss"])

    if train_loss is None and val_loss is None:
        generic_loss = _first_match(list(df.columns), ALIASES["loss"])
        train_loss = generic_loss

    ignored = {step, train_loss, val_loss}
    preferred_metric_names = ["accuracy", "acc", "f1", "auc", "precision", "recall", "map"]
    primary_metric = _first_match(list(df.columns), preferred_metric_names)
    if primary_metric is None:
        candidates = [column for column in numeric if column not in ignored]
        primary_metric = candidates[0] if candidates else None

    return Columns(step=step, train_loss=train_loss, val_loss=val_loss, primary_metric=primary_metric)


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _slope(values: pd.Series) -> float | None:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size < 3:
        return None
    x = np.arange(clean.size, dtype=float)
    return float(np.polyfit(x, clean, 1)[0])


def _coefficient_of_variation(values: pd.Series) -> float | None:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size < 3:
        return None
    mean = float(np.mean(np.abs(clean)))
    if mean < 1e-12:
        return None
    return float(np.std(clean) / mean)


def diagnose(df: pd.DataFrame, name: str) -> dict[str, Any]:
    cols = detect_columns(df)
    ordered = df.sort_values(cols.step).reset_index(drop=True)
    findings: list[dict[str, str]] = []
    suggestions: list[str] = []
    status = "healthy"

    train = ordered[cols.train_loss] if cols.train_loss else None
    val = ordered[cols.val_loss] if cols.val_loss else None

    overfitting_score = 0.0
    if train is not None and val is not None and len(ordered) >= 5:
        split = max(2, int(len(ordered) * 0.7))
        train_tail = _slope(train.iloc[split:])
        val_tail = _slope(val.iloc[split:])
        final_gap = _safe_float(val.iloc[-1] - train.iloc[-1])
        scale = max(abs(_safe_float(train.iloc[-1]) or 0.0), 1e-8)
        normalized_gap = (final_gap or 0.0) / scale
        if train_tail is not None and val_tail is not None:
            if train_tail < 0 and val_tail > 0:
                overfitting_score += 0.7
            if normalized_gap > 0.25:
                overfitting_score += 0.3
        if overfitting_score >= 0.5:
            status = "warning"
            findings.append({
                "type": "overfitting",
                "severity": "high" if overfitting_score >= 0.8 else "medium",
                "message": "Training loss improves while validation loss degrades or remains substantially worse.",
            })
            suggestions.extend([
                "Add or strengthen regularization such as weight decay or dropout.",
                "Use early stopping near the best validation epoch.",
                "Reduce model capacity or increase augmentation/data diversity.",
            ])

    instability_metric = val if val is not None else train
    instability_score = 0.0
    if instability_metric is not None:
        diffs = pd.to_numeric(instability_metric, errors="coerce").diff().dropna()
        cv = _coefficient_of_variation(diffs)
        if cv is not None:
            instability_score = min(cv / 2.5, 1.0)
        values = pd.to_numeric(instability_metric, errors="coerce")
        if np.isinf(values).any() or values.isna().mean() > 0.1:
            instability_score = 1.0
        if instability_score >= 0.55:
            status = "failed" if instability_score >= 0.85 else "warning"
            findings.append({
                "type": "instability",
                "severity": "high" if instability_score >= 0.85 else "medium",
                "message": "The optimization curve is noisy, discontinuous, or shows large step-to-step oscillations.",
            })
            suggestions.extend([
                "Lower the learning rate, initially by 2× to 10×.",
                "Increase effective batch size or use gradient accumulation.",
                "Enable gradient clipping and inspect input normalization.",
            ])

    convergence_metric = val if val is not None else train
    convergence = {"state": "unknown", "estimated_remaining_steps": None}
    if convergence_metric is not None and len(ordered) >= 5:
        clean = pd.to_numeric(convergence_metric, errors="coerce").dropna()
        recent = clean.tail(max(3, len(clean) // 4))
        slope = _slope(recent)
        total_change = abs(float(clean.iloc[0] - clean.iloc[-1])) if len(clean) > 1 else 0.0
        threshold = max(total_change * 0.01, 1e-6)
        if slope is not None and abs(slope) <= threshold:
            convergence = {"state": "converged", "estimated_remaining_steps": 0}
        elif slope is not None and slope < 0:
            convergence = {
                "state": "improving",
                "estimated_remaining_steps": int(min(max(abs(clean.iloc[-1] / slope) * 0.1, 1), 10000)),
            }
        elif slope is not None:
            convergence = {"state": "diverging", "estimated_remaining_steps": None}
            status = "failed"
            findings.append({
                "type": "divergence",
                "severity": "high",
                "message": "The selected loss curve is trending in the wrong direction near the end of training.",
            })

    if not findings:
        findings.append({
            "type": "healthy",
            "severity": "low",
            "message": "No strong failure signature was detected by the MVP rules.",
        })
        suggestions.append("Continue the run or compare it with more completed experiments before changing hyperparameters.")

    best_index = None
    best_value = None
    if val is not None:
        numeric_val = pd.to_numeric(val, errors="coerce")
        if numeric_val.notna().any():
            best_index = int(numeric_val.idxmin())
            best_value = _safe_float(numeric_val.loc[best_index])
    elif cols.primary_metric:
        metric = pd.to_numeric(ordered[cols.primary_metric], errors="coerce")
        if metric.notna().any():
            best_index = int(metric.idxmax())
            best_value = _safe_float(metric.loc[best_index])

    series_columns = []
    for column in [cols.train_loss, cols.val_loss, cols.primary_metric]:
        if column and column not in series_columns:
            series_columns.append(column)

    series = []
    for _, row in ordered.iterrows():
        point = {"step": _safe_float(row[cols.step])}
        for column in series_columns:
            point[column] = _safe_float(row[column])
        series.append(point)

    explanation = " ".join(item["message"] for item in findings)

    return {
        "name": name,
        "status": status,
        "columns": {
            "step": cols.step,
            "train_loss": cols.train_loss,
            "val_loss": cols.val_loss,
            "primary_metric": cols.primary_metric,
        },
        "summary": {
            "rows": len(ordered),
            "best_step": _safe_float(ordered.loc[best_index, cols.step]) if best_index is not None else None,
            "best_value": best_value,
            "overfitting_score": round(overfitting_score, 3),
            "instability_score": round(instability_score, 3),
            "convergence": convergence,
        },
        "findings": findings,
        "suggestions": list(dict.fromkeys(suggestions)),
        "explanation": explanation,
        "series": series,
    }


def rank_hyperparameters(run_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in run_summaries:
        config = run.get("config") or {}
        target = run.get("target")
        if target is not None:
            rows.append({**config, "__target": target})
    if len(rows) < 5:
        return []

    frame = pd.DataFrame(rows)
    numeric = frame.select_dtypes(include=[np.number]).drop(columns=["__target"], errors="ignore")
    if numeric.shape[1] == 0:
        return []

    aligned = pd.concat([numeric, frame["__target"]], axis=1).dropna()
    if len(aligned) < 5:
        return []

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(aligned[numeric.columns], aligned["__target"])
    ranked = sorted(zip(numeric.columns, model.feature_importances_), key=lambda item: item[1], reverse=True)
    return [{"hyperparameter": name, "importance": round(float(score), 4)} for name, score in ranked]
