"""
Панель ревеню-менеджера: HTML-страница по данным витрины.

На панели: пять ключевых показателей порции, ожидаемое число отмен по
датам заезда, доля отмен и потерянная выручка по порциям, таблица
мониторинга и брони высокого риска. Графики рисуются в matplotlib и
вставляются в страницу как SVG.
"""

import html
import io
import sqlite3

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src.monitoring.batches import alerts, decision

matplotlib.use("Agg")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none"})
BLUE = "#4C72B0"
ORANGE = "#DD8452"
MONTHS = ["янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен",
          "окт", "ноя", "дек"]


def num(v, digits=0):
    """Число по-русски: 12 345,6 (между разрядами неразрывный пробел)."""
    return f"{v:,.{digits}f}".replace(",", "\u202f").replace(".", ",")


def pct(v, digits=1):
    return num(v * 100, digits) + " %"


def to_svg(fig):
    for ax in fig.axes:
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, pos: num(v)))
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight")
    plt.close(fig)
    text = buf.getvalue()
    return text[text.index("<svg"):]


def short_period(row):
    # например "июл–авг 17"
    s = pd.Timestamp(row.period_start)
    e = pd.Timestamp(row.period_end)
    return f"{MONTHS[s.month - 1]}–{MONTHS[e.month - 1]} {e:%y}"


def batch_labels(m):
    labels = []
    for row in m.itertuples():
        labels.append(f"{row.batch:02d}\n{short_period(row)}")
    return labels


def chart_dates(pred):
    """Ожидаемое число отмен (сумма вероятностей) по датам заезда."""
    by_date = pred.pivot_table(index="arrival_date", columns="hotel",
                               values="probability", aggfunc="sum")
    by_date = by_date.fillna(0).sort_index()
    dates = pd.to_datetime(by_date.index)
    city = by_date.get("City Hotel", 0)
    resort = by_date.get("Resort Hotel", 0)

    fig, ax = plt.subplots(figsize=(13.5, 3.0))
    ax.bar(dates, city, width=0.8, color=BLUE, label="City Hotel")
    ax.bar(dates, resort, width=0.8, bottom=city, color=ORANGE,
           label="Resort Hotel")
    ax.set_ylabel("Ожидаемых отмен")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
    ax.xaxis.set_major_locator(
        matplotlib.dates.DayLocator(bymonthday=[1, 8, 15, 22]))
    ax.legend(loc="upper left", ncol=2, frameon=False)
    ax.margins(x=0.01)
    return to_svg(fig)


def chart_shares(m):
    """Прогнозная и фактическая доля отмен по порциям."""
    x = batch_labels(m)
    pred = m["pred_share"] * 100
    fact = m["actual_share"] * 100
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.plot(x, pred, "o--", color=BLUE, label="Прогноз")
    ax.plot(x, fact, "o-", color="black", label="Факт по меткам")
    ax.set_ylabel("Доля отмен, %")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    ax.set_ylim(min(pred.min(), fact.min()) - 3,
                max(pred.max(), fact.max()) + 4)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    return to_svg(fig)


def chart_revenue(m):
    """Ожидаемая потерянная выручка по порциям, тыс. евро."""
    x = batch_labels(m)
    values = m["lost_revenue"] / 1000
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    bars = ax.bar(x, values, color=ORANGE, width=0.6)
    for bar, v in zip(bars, values):
        ax.annotate(num(v), (bar.get_x() + bar.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=8,
                    xytext=(0, 2), textcoords="offset points")
    ax.set_ylabel("Тыс. евро")
    ax.set_ylim(0, values.max() * 1.18)
    return to_svg(fig)


CSS = """
* { box-sizing: border-box; }
body { margin: 0; background: #f4f5f7; color: #1f2933;
       font: 14px/1.4 "DejaVu Sans", Arial, sans-serif; }
header { background: #1f3a5f; color: #fff; padding: 14px 28px;
         display: flex; justify-content: space-between; align-items: center; }
header h1 { font-size: 19px; margin: 0; font-weight: 600; }
header .meta { font-size: 12.5px; opacity: .85; text-align: right; }
main { padding: 18px 28px 28px; max-width: 1280px; margin: 0 auto; }
nav { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
nav a { padding: 7px 14px; border-radius: 6px; background: #fff;
        color: #1f3a5f; text-decoration: none; border: 1px solid #d5dae1;
        font-size: 13px; }
nav a.on { background: #1f3a5f; color: #fff; border-color: #1f3a5f; }
.kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
.card { background: #fff; border-radius: 8px; padding: 14px 16px;
        border: 1px solid #e1e5ea; }
.kpi .label { font-size: 12.5px; color: #5b6673; }
.kpi .value { font-size: 26px; font-weight: 600; margin: 4px 0 2px; }
.kpi .sub { font-size: 12px; color: #5b6673; }
h2 { font-size: 15px; margin: 0 0 8px; font-weight: 600; }
.note { font-size: 12px; color: #5b6673; margin: -4px 0 6px; }
.row { display: grid; gap: 12px; margin-top: 12px; }
.two { grid-template-columns: 1fr 1fr; }
svg { width: 100%; height: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 6px 8px; border-bottom: 1px solid #e8ebef;
         text-align: left; }
th { color: #5b6673; font-weight: 600; font-size: 12px; }
td.n, th.n { text-align: right; }
.badge { display: inline-block; padding: 1px 8px; border-radius: 10px;
         font-size: 12px; }
.ok { background: #e6f4ea; color: #1e6b34; }
.bad { background: #fde8e8; color: #a12828; }
.wait { background: #eef0f3; color: #5b6673; }
tr.sel td { background: #f3f6fb; }
"""


def badge(flag, text):
    # зелёная или красная метка в таблице мониторинга
    if flag is None:
        return '<span class="badge wait">метки не получены</span>'
    if flag:
        return f'<span class="badge bad">{text}</span>'
    return f'<span class="badge ok">{text}</span>'


def monitoring_rows(m, psi, mon, train_share, current):
    rows = []
    for r in m.itertuples():
        part = psi[psi["batch"] == r.batch]
        psi_values = dict(zip(part["feature"], part["value"]))
        metrics = {"pred_share": r.pred_share, "roc_auc": r.roc_auc,
                   "actual_share": None}
        if not pd.isna(r.actual_share):
            metrics["actual_share"] = r.actual_share
        a = alerts(metrics, psi_values, mon, train_share)

        cells = [badge(a["psi"][0], a["psi"][1]),
                 badge(a["pred_drift"][0],
                       num(a["pred_drift"][1], 1) + " п. п.")]
        if a["fact_gap"][0] is None:
            cells.append(badge(None, ""))
            cells.append(badge(None, ""))
        else:
            cells.append(badge(a["fact_gap"][0],
                               num(a["fact_gap"][1], 1) + " п. п."))
            cells.append(badge(a["auc_drop"][0], num(a["auc_drop"][1], 3)))
        action = decision(a, psi_values, mon)

        auc = "—" if pd.isna(r.roc_auc) else num(r.roc_auc, 3)
        sel = ' class="sel"' if r.batch == current else ""
        rows.append(f"<tr{sel}><td>{r.batch:02d}</td><td class='n'>{auc}"
                    f"</td><td>{'</td><td>'.join(cells)}</td>"
                    f"<td>{action}</td></tr>")
    return "\n".join(rows)


def high_risk_rows(pred):
    # брони высокого риска, первые 12 по ожидаемой потере выручки
    top = pred[pred["risk"] == "высокий"].copy()
    top["revenue"] = top["adr"] * top["total_nights"]
    top["loss"] = top["revenue"] * top["probability"]
    top = top.sort_values(["loss", "probability"], ascending=False).head(12)
    rows = []
    for t in top.itertuples():
        rows.append(
            f"<tr><td>{t.booking_id}</td><td>{t.hotel}</td>"
            f"<td>{pd.Timestamp(t.arrival_date):%d.%m.%Y}</td>"
            f"<td>{t.market_segment}</td><td>{t.deposit_type}</td>"
            f"<td class='n'>{t.lead_time}</td><td class='n'>{t.total_nights}"
            f"</td><td class='n'>{num(t.revenue, 0)}</td>"
            f"<td class='n'>{num(t.probability, 3)}</td>"
            f"<td class='n'><b>{num(t.loss, 0)}</b></td></tr>")
    return "\n".join(rows)


def render(mart_path, params, info, batch=None):
    con = sqlite3.connect(mart_path)
    m = pd.read_sql("SELECT * FROM batch_metrics ORDER BY batch", con)
    psi = pd.read_sql("SELECT * FROM psi", con)
    if batch is None:
        batch = int(m["batch"].max())
    pred = pd.read_sql("SELECT * FROM predictions WHERE batch = ?",
                       con, params=(batch,))
    con.close()
    r = m.set_index("batch").loc[batch]
    mon = params["monitoring"]
    threshold = info["threshold"]

    tabs = ""
    for b in m.itertuples():
        cls = " class=on" if b.batch == batch else ""
        tabs += (f'<a href="/dashboard?batch={b.batch}"{cls}>Порция '
                 f'{b.batch:02d} · {short_period(b)}</a>')

    if pd.isna(r.actual_share):
        fact = "метки не получены"
        fact_sub = ""
    else:
        fact = pct(r.actual_share)
        lower = "ниже" if r.pred_share < r.actual_share else "выше"
        gap = abs(r.actual_share - r.pred_share) * 100
        fact_sub = (f"ROC-AUC {num(r.roc_auc, 3)}, прогноз {lower} "
                    f"на {num(gap, 1)} п. п.")
    kpis = [
        ("Броней в порции", num(r.rows_out),
         f"City {num(r.rows_city)} · Resort {num(r.rows_resort)}; "
         f"исключено {pct(r.excluded_share)}"),
        ("Прогнозная доля отмен", pct(r.pred_share),
         f"City {pct(r.pred_share_city)} · Resort "
         f"{pct(r.pred_share_resort)}"),
        ("Брони высокого риска", num(r.high_risk),
         f"{pct(r.high_risk_share)} порции, вероятность ≥ "
         f"{num(threshold, 2)}"),
        ("Ожидаемая потерянная выручка",
         num(r.lost_revenue / 1000) + " тыс. €",
         "цена × ночи × вероятность отмены"),
        ("Фактическая доля отмен", fact, fact_sub),
    ]
    kpi_html = ""
    for label, value, sub in kpis:
        kpi_html += (f'<div class="card kpi"><div class="label">'
                     f'{html.escape(label)}</div><div class="value">{value}'
                     f'</div><div class="sub">{sub}</div></div>')

    updated = pd.Timestamp(m["scored_at"].max())
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Прогноз отмен бронирований — панель</title>
<style>{CSS}</style></head><body>
<header><h1>Прогноз отмен бронирований · панель ревеню-менеджера</h1>
<div class="meta">Модель {info["version"]}, порог высокого риска
{num(threshold, 2)}<br>Витрина обновлена
{updated:%d.%m.%Y %H:%M}</div></header>
<main>
<nav>{tabs}</nav>
<div class="kpis">{kpi_html}</div>
<div class="row"><div class="card">
<h2>Ожидаемое число отмен по датам заезда — порция {batch:02d}</h2>
<p class="note">Сумма вероятностей отмены броней на дату: ориентир
объёма овербукинга по каждому отелю</p>
{chart_dates(pred)}</div></div>
<div class="row two">
<div class="card"><h2>Доля отмен по порциям: прогноз и факт</h2>
{chart_shares(m)}</div>
<div class="card"><h2>Ожидаемая потерянная выручка по порциям</h2>
{chart_revenue(m)}</div></div>
<div class="row"><div class="card"><h2>Мониторинг модели по порциям</h2>
<p class="note">Пороги: PSI &gt; {num(mon['psi_limit'], 1)},
отклонение доли отмен &gt; {mon['drift_pp']}&nbsp;п.&nbsp;п.,
падение ROC-AUC &gt; {num(mon['auc_drop'], 2)}
относительно {num(mon['reference_auc'], 3)}</p>
<table><tr><th>Порция</th><th class="n">ROC-AUC</th>
<th>PSI &gt; 0,2</th><th>Дрейф прогнозов</th><th>Факт и прогноз</th>
<th>Падение ROC-AUC</th><th>Действие</th></tr>
{monitoring_rows(m, psi, mon, info["data"]["cancel_share"], batch)}</table>
</div></div>
<div class="row"><div class="card">
<h2>Брони высокого риска — порция {batch:02d}: {num(r.high_risk)}
броней, первые 12 по ожидаемой потере выручки</h2>
<p class="note">Кандидаты на звонок гостю или запрос предоплаты; полный
список — GET /api/high-risk?batch={batch}</p>
<table><tr><th>Бронь</th><th>Отель</th><th>Заезд</th><th>Сегмент</th>
<th>Депозит</th><th class="n">Срок, дн.</th><th class="n">Ночей</th>
<th class="n">Выручка, €</th><th class="n">Вероятность</th>
<th class="n">Ожидаемая потеря, €</th></tr>
{high_risk_rows(pred)}</table></div></div>
</main></body></html>"""
