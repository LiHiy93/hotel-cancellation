"""
Разбиение по времени, блоки кросс-валидации и расчёт метрик.

Общий модуль для сценариев experiments.py (сравнение моделей) и
train.py (обучение итоговой модели).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, cross_validate

from src.features.build import TARGET

# основная метрика ROC-AUC, вспомогательные PR-AUC и оценка Брайера;
# F1 и полнота при стандартном пороге 0,5 приводятся для справки
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
           "brier": "neg_brier_score", "f1": "f1", "recall": "recall"}


def split_by_time(df, test_start):
    """Обучающая выборка - заезды до test_start, тестовая - после.

    Тестовая выборка используется только для итоговой оценки модели.
    """
    date = pd.to_datetime(df["arrival_date"])
    return (df[date < test_start].reset_index(drop=True),
            df[date >= test_start].reset_index(drop=True))


def time_folds(dates, n_splits=5):
    """Блоки кросс-валидации по месяцам заезда (расширяющееся окно).

    Модель обучается на более ранних месяцах и проверяется на
    следующих. Граница блока проходит между месяцами, поэтому брони
    одной группы (одна дата заезда) не попадают в обучение и проверку
    одновременно.
    """
    months = pd.to_datetime(dates).dt.to_period("M")
    uniq = np.array(sorted(months.unique()))
    folds = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(uniq):
        folds.append((np.flatnonzero(months.isin(uniq[tr])),
                      np.flatnonzero(months.isin(uniq[va]))))
    return folds


def fold_periods(dates, folds):
    """Периоды и размеры блоков - для отчёта."""
    d = pd.to_datetime(dates)
    rows = []
    for k, (tr, va) in enumerate(folds, start=1):
        rows.append({"fold": k,
                     "train": f"{d[tr].min():%m.%Y}-{d[tr].max():%m.%Y}",
                     "valid": f"{d[va].min():%m.%Y}-{d[va].max():%m.%Y}",
                     "n_train": len(tr), "n_valid": len(va)})
    return pd.DataFrame(rows)


def evaluate(model, X, y, folds, train_score=False):
    """Метрики модели по блокам кросс-валидации: среднее и разброс."""
    res = cross_validate(model, X, y, cv=folds, scoring=SCORING,
                         return_train_score=train_score)
    out = {"roc_auc": res["test_roc_auc"].mean(),
           "roc_auc_std": res["test_roc_auc"].std(),
           "roc_auc_folds": res["test_roc_auc"].round(4).tolist(),
           "pr_auc": res["test_pr_auc"].mean(),
           "brier": -res["test_brier"].mean(),
           "f1": res["test_f1"].mean(),
           "recall": res["test_recall"].mean(),
           "fit_time": res["fit_time"].mean()}
    if train_score:
        out["train_roc_auc"] = res["train_roc_auc"].mean()
    return out


def xy(df):
    """Признаки и целевая переменная из таблицы признаков."""
    return df.drop(columns=[TARGET]), df[TARGET]
