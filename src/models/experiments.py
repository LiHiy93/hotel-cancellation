"""
Эксперименты: базовые решения, линейные модели, методы классификации,
ансамбли, польза новых признаков, подбор гиперпараметров.

Все модели сравниваются по одной схеме: обучающая выборка (заезды до
train.test_start), пять блоков кросс-валидации по месяцам заезда.
Тестовая выборка здесь не используется.

Запуск из корня репозитория:  python -m src.models.experiments
Результаты: reports/experiments.csv (журнал экспериментов),
reports/pr3_results.json (числа для отчёта), reports/figures/pr3_*.png
"""

import hashlib
import json
import time
from datetime import date

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.features.build import (CAT_BASE, CAT_COLS, CAT_NEW, NUM_BASE,
                                NUM_COLS, ROOT, load_params,
                                make_pipeline, prepare)
from src.models.validation import (SCORING, evaluate, fold_periods,
                                   split_by_time, time_folds, xy)

matplotlib.use("Agg")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.grid": True, "grid.alpha": 0.3})
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
LOG = []                  # журнал экспериментов -> experiments.csv
RES = {}                  # числа для отчёта -> pr3_results.json


def comma(v, digits=3):
    return f"{v:.{digits}f}".replace(".", ",")


def log(group, name, params, r, features="все без country"):
    """Запись эксперимента в журнал."""
    LOG.append({
        "id": len(LOG) + 1, "group": group, "model": name,
        "params": json.dumps(params, ensure_ascii=False),
        "features": features,
        **{k: (round(float(v), 4) if isinstance(v, float) else v)
           for k, v in r.items()},
        "date": date.today().isoformat()})
    print(f"{len(LOG):3d} {group:12s} {name:28s} "
          f"ROC-AUC {r['roc_auc']:.4f}", flush=True)
    return r


def run(group, name, model, params, X, y, folds, num=NUM_COLS,
        cat=CAT_COLS, features="все без country", train_score=False):
    """Кросс-валидация модели в общем пайплайне и запись в журнал."""
    r = evaluate(make_pipeline(model, num, cat), X, y, folds,
                 train_score)
    return log(group, name, params, r, features)


def lr(c=1.0, l1=False, **kw):
    return LogisticRegression(C=c, l1_ratio=1 if l1 else 0,
                              solver="liblinear", max_iter=2000, **kw)


def rule_baseline(X, y, folds):
    """Правило: бронь сделана больше чем за 30 дней и без пожеланий."""
    pred = ((X["lead_time"] > 30)
            & (X["total_of_special_requests"] == 0)).astype(int)
    auc, f1, rec = [], [], []
    for _, va in folds:
        auc.append(roc_auc_score(y.iloc[va], pred.iloc[va]))
        f1.append(f1_score(y.iloc[va], pred.iloc[va]))
        rec.append(recall_score(y.iloc[va], pred.iloc[va]))
    return {"roc_auc": np.mean(auc), "roc_auc_std": np.std(auc),
            "roc_auc_folds": np.round(auc, 4).tolist(),
            "pr_auc": np.nan, "brier": np.nan, "f1": np.mean(f1),
            "recall": np.mean(rec), "fit_time": 0.0}


def regularization_path(X, y, folds, grid):
    """ROC-AUC и число ненулевых коэффициентов при разной силе C."""
    path = []
    for l1 in (False, True):
        for c in grid:
            name = f"LR {'L1' if l1 else 'L2'}"
            r = run("lr_path", name, lr(c, l1), {"C": c}, X, y, folds)
            coef = make_pipeline(lr(c, l1)).fit(X, y)[-1].coef_
            path.append({"penalty": "L1" if l1 else "L2", "C": c,
                         "roc_auc": r["roc_auc"],
                         "std": r["roc_auc_std"],
                         "nonzero": int((np.abs(coef) > 1e-6).sum()),
                         "total": int(coef.size)})
    return pd.DataFrame(path)


def coefficients(X, y, c):
    """Коэффициенты L2-модели, обученной на всей обучающей выборке."""
    model = make_pipeline(lr(c)).fit(X, y)
    names = model[0].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    s = pd.Series(model[-1].coef_[0], index=names)
    return s.reindex(s.abs().sort_values(ascending=False).index)


def tree_depth_curve(X, y, folds, depths):
    rows = []
    for d in depths:
        r = run("tree_depth", "Дерево решений",
                DecisionTreeClassifier(max_depth=d, random_state=42),
                {"max_depth": d}, X, y, folds, train_score=True)
        rows.append({"depth": d, "label": "без огр." if d is None
                     else str(d), "train": r["train_roc_auc"],
                     "valid": r["roc_auc"]})
    return rows


def feature_usefulness(X, y, folds, models):
    """Базовые признаки, все признаки и все без одного нового."""
    sets = {"только исходные": (NUM_BASE, CAT_BASE),
            "все признаки": (NUM_COLS, CAT_COLS)}
    drop = [["lead_time_group"], ["total_nights"], ["arrival_weekday"],
            ["has_special_requests"], ["had_cancellations"],
            ["group_size"], ["has_agent", "has_company"]]
    for cols in drop:
        sets["без " + ", ".join(cols)] = (
            [c for c in NUM_COLS if c not in cols],
            [c for c in CAT_COLS if c not in cols])
    table = {}
    for fname, (num, cat) in sets.items():
        table[fname] = {}
        for mname, (model, params) in models.items():
            r = run("features", mname, model, params, X, y, folds,
                    num, cat, features=fname)
            table[fname][mname] = r["roc_auc"]
    return pd.DataFrame(table).T


def grid_search(name, model, grid, X, y, folds):
    """Перебор по сетке; каждый набор записывается в журнал."""
    gs = GridSearchCV(make_pipeline(model), grid, scoring=SCORING,
                      cv=folds, refit=False)
    gs.fit(X, y)
    cv = gs.cv_results_
    for i, p in enumerate(cv["params"]):
        params = {k.replace("model__", ""): v for k, v in p.items()}
        r = {"roc_auc": cv["mean_test_roc_auc"][i],
             "roc_auc_std": cv["std_test_roc_auc"][i],
             "roc_auc_folds": [round(float(cv[f"split{k}_test_roc_auc"]
                                           [i]), 4)
                               for k in range(len(folds))],
             "pr_auc": cv["mean_test_pr_auc"][i],
             "brier": -cv["mean_test_brier"][i],
             "f1": cv["mean_test_f1"][i],
             "recall": cv["mean_test_recall"][i],
             "fit_time": cv["mean_fit_time"][i]}
        log("tuning", name, params, r)
    best = int(np.argmax(cv["mean_test_roc_auc"]))
    return {k.replace("model__", ""): v
            for k, v in cv["params"][best].items()}


def plot_regularization(path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for pen, color in (("L2", "#4C72B0"), ("L1", "#DD8452")):
        p = path[path.penalty == pen]
        ax[0].errorbar(p.C, p.roc_auc, yerr=p["std"], marker="o",
                       capsize=3, color=color, label=pen)
        ax[1].plot(p.C, p.nonzero, marker="o", color=color, label=pen)
    for a in ax:
        a.set_xscale("log")
        a.set_xlabel("Параметр C (меньше C – сильнее регуляризация)")
        a.legend()
    ax[0].set_ylabel("ROC-AUC (среднее ± ст. откл.)")
    ax[0].set_title("Качество на кросс-валидации")
    ax[1].set_ylabel("Число ненулевых коэффициентов")
    ax[1].set_title("Число признаков в модели")
    for a in ax:
        a.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    fig.tight_layout()
    fig.savefig(FIG / "pr3_regularization.png", dpi=200)


def plot_coefficients(coef, c, n=15):
    top = coef.head(n)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#DD8452" if v > 0 else "#4C72B0" for v in top]
    ax.barh(top.index, top.values, color=colors)
    ax.axvline(0, color="gray", lw=1)
    ax.set_xlabel("Коэффициент при стандартизованном признаке "
                  "(> 0 – риск отмены выше)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.set_title(f"{n} наибольших по модулю коэффициентов "
                 f"L2-модели (C = {comma(c, 4)})")
    fig.tight_layout()
    fig.savefig(FIG / "pr3_coefficients.png", dpi=200)


def plot_tree_depth(curve):
    c = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(c.label, c.train, marker="o", label="Обучающие блоки")
    ax.plot(c.label, c.valid, marker="o", label="Проверочные блоки")
    ax.set_xlabel("Максимальная глубина дерева (max_depth)")
    ax.set_ylabel("ROC-AUC (среднее по 5 блокам)")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pr3_tree_depth.png", dpi=200)


def plot_models(summary, chosen):
    s = summary[::-1]
    colors = ["#DD8452" if m == chosen else "#8C8C8C" if i >= len(s) - 2
              else "#4C72B0" for i, m in enumerate(s.model)]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.barh(s.model, s.roc_auc, xerr=s.roc_auc_std, color=colors,
            capsize=3)
    for i, (v, e) in enumerate(zip(s.roc_auc, s.roc_auc_std)):
        ax.text(v + e + 0.008, i, comma(v), va="center", fontsize=9)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("ROC-AUC на кросс-валидации (среднее ± ст. откл.)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
    fig.tight_layout()
    fig.savefig(FIG / "pr3_models.png", dpi=200)


def main():
    params = load_params()["train"]
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data/features/initial.csv")
    train, test = split_by_time(df, params["test_start"])
    X, y = xy(train)
    folds = time_folds(X["arrival_date"], params["n_splits"])
    RES["sizes"] = {"all": len(df), "train": len(train),
                    "test": len(test), "train_share": len(train) / len(df),
                    "cancel_train": y.mean(),
                    "cancel_test": test["is_canceled"].mean()}
    periods = fold_periods(X["arrival_date"], folds)
    periods["cancel_valid"] = [y.iloc[va].mean() for _, va in folds]
    RES["folds"] = periods.to_dict("records")

    # повторяемость пайплайна: два запуска на одном файле
    md5 = [hashlib.md5(prepare(ROOT / "data/initial/initial.csv")[0]
                       .to_csv(index=False, lineterminator="\n")
                       .encode()).hexdigest() for _ in range(2)]
    RES["repeat_md5"] = md5

    # признак country: доля Португалии по итоговому статусу брони
    raw = pd.read_csv(ROOT / "data/initial/initial.csv")
    RES["prt_by_status"] = (raw.country.eq("PRT")
                            .groupby(raw.reservation_status).mean()
                            .to_dict())
    rs = params["random_state"]
    country = {}
    for name, model in (("LR (C = 1)", lr(1.0)),
                        ("HGB", HistGradientBoostingClassifier(
                            early_stopping=False, random_state=rs)),
                        ("RF", RandomForestClassifier(
                            n_estimators=300, n_jobs=-1,
                            random_state=rs))):
        with_c = run("country", name, model, {}, X, y, folds,
                     cat=CAT_COLS + ["country"], features="все + country")
        without = run("country", name, model, {}, X, y, folds)
        country[name] = {"with": with_c["roc_auc"],
                         "without": without["roc_auc"]}
    RES["country"] = country

    # 1. базовые решения
    log("baseline", "Наиболее частый класс", {},
        evaluate(make_pipeline(DummyClassifier(strategy="prior")),
                 X, y, folds))
    log("baseline", "Правило: срок > 30 дн. и нет пожеланий", {},
        rule_baseline(X, y, folds))

    # 2. линейные модели: путь регуляризации и коэффициенты
    grid = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
    path = regularization_path(X, y, folds, grid)
    RES["lr_path"] = path.to_dict("records")
    best_c = {pen: float(p.loc[p.roc_auc.idxmax(), "C"])
              for pen, p in path.groupby("penalty")}
    RES["lr_best_c"] = best_c
    coef = coefficients(X, y, best_c["L2"])
    RES["coef"] = coef.round(3).to_dict()
    RES["coef_total"] = len(coef)
    plot_regularization(path)
    plot_coefficients(coef, best_c["L2"])

    # 3. методы классификации разной природы
    for k in (25, 100):
        run("knn", "k ближайших соседей", KNeighborsClassifier(k),
            {"n_neighbors": k}, X, y, folds)
    curve = tree_depth_curve(X, y, folds, list(range(1, 21)) + [None])
    RES["tree_curve"] = curve
    plot_tree_depth(curve)

    # 4. ансамбли с параметрами по умолчанию
    rf0 = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                 random_state=rs)
    hgb0 = HistGradientBoostingClassifier(early_stopping=False,
                                          random_state=rs)
    run("ensemble", "Случайный лес", rf0, {"n_estimators": 300},
        X, y, folds)
    run("ensemble", "Градиентный бустинг", hgb0, {}, X, y, folds)

    # 5. польза новых признаков
    usefulness = feature_usefulness(X, y, folds, {
        "LR": (lr(1.0), {"C": 1}), "HGB": (hgb0, {}),
        "RF": (rf0, {"n_estimators": 300})})
    RES["usefulness"] = usefulness.to_dict("index")

    # 6. подбор гиперпараметров двух лучших ансамблей
    best_rf = grid_search("Случайный лес", rf0, {
        "model__max_features": ["sqrt", "log2", 0.3],
        "model__min_samples_leaf": [1, 5, 20, 50]}, X, y, folds)
    best_hgb = grid_search("Градиентный бустинг", hgb0, {
        "model__learning_rate": [0.03, 0.1],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__max_iter": [100, 300],
        "model__min_samples_leaf": [20, 200]}, X, y, folds)
    RES["best_rf"], RES["best_hgb"] = best_rf, best_hgb

    # 7. сводная таблица и выбор итоговой модели
    log_df = pd.DataFrame(LOG)
    REPORTS.mkdir(exist_ok=True)
    log_df.to_csv(REPORTS / "experiments.csv", index=False,
                  lineterminator="\n")

    def pick(group, model=None, **match):
        rows = log_df[log_df.group == group]
        if model:
            rows = rows[rows.model == model]
        params = rows.params.map(json.loads)
        ok = [all(p.get(k) == v for k, v in match.items())
              for p in params]
        return rows[ok].iloc[0]

    best_depth = max(curve, key=lambda row: row["valid"])["depth"]
    summary = pd.DataFrame([
        pick("baseline", "Наиболее частый класс"),
        pick("baseline", "Правило: срок > 30 дн. и нет пожеланий"),
        pick("lr_path", "LR L2", C=best_c["L2"]),
        pick("lr_path", "LR L1", C=best_c["L1"]),
        pick("knn", n_neighbors=100),
        pick("tree_depth", max_depth=best_depth),
        pick("tree_depth", max_depth=None),
        pick("ensemble", "Случайный лес"),
        pick("tuning", "Случайный лес", **best_rf),
        pick("ensemble", "Градиентный бустинг"),
        pick("tuning", "Градиентный бустинг", **best_hgb),
    ])
    names = ["Наиболее частый класс", "Правило: срок > 30 дн. и нет "
             "пожеланий", f"LR, L2 (C = {comma(best_c['L2'], 4)})",
             f"LR, L1 (C = {comma(best_c['L1'], 4)})", "kNN (k = 100)",
             f"Дерево (глубина {best_depth})", "Дерево без огр. глубины",
             "Случайный лес (по умолчанию)", "Случайный лес (подбор)",
             "Град. бустинг (по умолчанию)", "Град. бустинг (подбор)"]
    summary["model"] = names
    # простота: меньше гиперпараметров и быстрее обучение
    summary["simplicity"] = [0, 0, 1, 1, 3, 2, 2, 4, 4, 5, 5]
    RES["summary"] = summary.drop(columns=["date"]).to_dict("records")

    # правило выбора: наибольший ROC-AUC; если другая модель уступает
    # лучшей меньше чем 0,005, но проще, выбирается более простая
    cand = summary.iloc[2:]
    close = cand[cand.roc_auc > cand.roc_auc.max() - 0.005]
    RES["chosen"] = close.sort_values(["simplicity", "roc_auc"],
                                      ascending=[True, False]
                                      ).iloc[0]["model"]
    plot_models(summary, RES["chosen"])
    RES["versions"] = {"sklearn": sklearn.__version__,
                       "pandas": pd.__version__,
                       "numpy": np.__version__}
    (REPORTS / "pr3_results.json").write_text(json.dumps(
        RES, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("Итоговая модель:", RES["chosen"])


if __name__ == "__main__":
    main()
