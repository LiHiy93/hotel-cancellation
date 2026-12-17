"""
Обучение итоговой модели на всей обучающей выборке и её сохранение.

Модель и параметры берутся из params.yaml (раздел train), выбор
модели обоснован результатами experiments.py. Сохраняется один файл
models/model_v1.joblib: пайплайн предобработки вместе с моделью, -
и описание models/model_v1.json для воспроизведения.

Запуск из корня репозитория:  python -m src.models.train
"""

import hashlib
import json
import platform
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from src.features.build import (CAT_COLS, NUM_COLS, ROOT, load_params,
                                make_pipeline)
from src.models.validation import evaluate, split_by_time, time_folds, xy

MODELS = ROOT / "models"
DATA = ROOT / "data/features/initial.csv"


def main():
    all_params = load_params()
    params = all_params["train"]
    df = pd.read_csv(DATA)
    train, _ = split_by_time(df, params["test_start"])
    X, y = xy(train)
    model = make_pipeline(RandomForestClassifier(
        **params["model"], n_jobs=-1, random_state=params["random_state"]))

    # контрольная оценка той же схемой, что и в experiments.py
    folds = time_folds(X["arrival_date"], params["n_splits"])
    cv = evaluate(model, X, y, folds)
    model.fit(X, y)

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "model_v1.joblib", compress=3)
    dates = pd.to_datetime(X["arrival_date"])
    info = {
        "version": "v1",
        "trained": date.today().isoformat(),
        "algorithm": "RandomForestClassifier",
        "params": {**params["model"],
                   "random_state": params["random_state"]},
        "data": {"file": "data/features/initial.csv",
                 "md5": hashlib.md5(DATA.read_bytes()).hexdigest(),
                 "train_period": f"{dates.min():%d.%m.%Y}-"
                                 f"{dates.max():%d.%m.%Y}",
                 "rows": len(X), "cancel_share": round(y.mean(), 4)},
        "features": {"numeric": NUM_COLS, "categorical": CAT_COLS},
        "cv": {"scheme": f"{params['n_splits']} блоков по месяцам заезда",
               "roc_auc": round(cv["roc_auc"], 4),
               "roc_auc_std": round(cv["roc_auc_std"], 4),
               "pr_auc": round(cv["pr_auc"], 4),
               "brier": round(cv["brier"], 4)},
        # порог выбран по функции ожидаемых потерь на прогнозах блоков
        # кросс-валидации (evaluate.threshold в params.yaml)
        "threshold": all_params["evaluate"]["threshold"],
        "versions": {"python": platform.python_version(),
                     "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (MODELS / "model_v1.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info["cv"], ensure_ascii=False))


if __name__ == "__main__":
    main()
