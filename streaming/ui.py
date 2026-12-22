"""Read-only local dashboard backed by PostgreSQL and Stage 3 metrics."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import altair as alt
import pandas as pd
import psycopg
import streamlit as st

from streaming.core import LABELS, MODELS
from streaming.db import connect

st.set_page_config(page_title="Лента новостей · AG News", page_icon="🗞️", layout="wide")
st.markdown(
    """<style>
.block-container {max-width:1390px;padding-top:3rem;padding-bottom:2.5rem}
div[data-testid="stMetric"] {padding:14px 18px;border:1px solid #8794ab44;
border-radius:14px;background:#8194ac09}
div[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-weight:650}
h1,h2,h3 {letter-spacing:-.03em}
</style>""",
    unsafe_allow_html=True,
)
st.caption("NEWS STREAM   /   APACHE KAFKA    •    POSTGRESQL")
st.title("Классификация новостей")
names = {
    "tfidf": "TF-IDF + Logistic Regression",
    "word2vec": "Word2Vec + MLP",
    "distilbert": "DistilBERT",
}
choices = ["Все модели", *MODELS]
with st.sidebar:
    st.header("Параметры ленты")
    model = st.selectbox(
        "Классификатор", choices, format_func=lambda x: names.get(x, x)
    )
    category = st.selectbox("Тематика", ["Все категории", *LABELS])
    source = st.selectbox("Источник", ["Все источники", "AG News", "synthetic"])
    run = st.text_input("ID запуска", placeholder="Все запуски").strip()
    refresh = st.toggle("Обновлять каждые 3 секунды", True)
    st.caption(
        "Фильтры действуют на ленту и её графики. Смена модели в фильтре не перезапускает обработчики."
    )
    st.button("Обновить сейчас", use_container_width=True)


def get_feed(conn):
    parts, vals = [], []
    for column, value, default in (
        ("model", model, choices[0]),
        ("category", category, "Все категории"),
        ("source", source, "Все источники"),
        ("run_id", run, ""),
    ):
        if value != default:
            parts.append(column + " = %s")
            vals.append(value)
    where = " AND ".join(parts) or "TRUE"

    def query(fields, tail=""):
        return conn.execute(
            f"SELECT {fields} FROM news_predictions WHERE {where} {tail}", vals
        ).fetchall()

    counts = query("category, count(*) n", "GROUP BY category")
    kpi = query("""count(*) n, count(*) FILTER(WHERE stored_at>=now()-interval '30 seconds')/30.0 rate,
        count(distinct worker) FILTER(WHERE stored_at>=now()-interval '30 seconds') workers,
        percentile_cont(.95) WITHIN GROUP (ORDER BY extract(epoch FROM stored_at-created_at)*1000) latency""")[
        0
    ]
    per_second = query(
        "date_trunc('second',stored_at) t, count(*) n",
        "AND stored_at>=now()-interval '2 minutes' GROUP BY 1 ORDER BY 1",
    )
    rows = query(
        """to_char(stored_at AT TIME ZONE 'UTC','HH24:MI:SS') AS "UTC",
        category AS "Прогноз",expected_category AS "Метка",confidence AS "Уверенность",
        body AS "Текст", model AS "Модель",worker AS "Обработчик",source AS "Источник",run_id AS "Запуск" """,
        "ORDER BY stored_at DESC LIMIT 100",
    )
    return kpi, counts, per_second, rows


def show_feed(conn):
    k, counts, points, rows = get_feed(conn)
    a, b, c, d = st.columns(4)
    a.metric("Обработано", f"{k['n']:,}".replace(",", " "))
    b.metric("Запись за 30 с", f"{k['rate']:.1f} /с")
    c.metric("Обработчики за 30 с", k["workers"])
    d.metric(
        "Задержка p95", f"{k['latency']:.0f} мс" if k["latency"] is not None else "—"
    )
    st.caption(
        "Задержка от создания сообщения до вставки в PostgreSQL. Время в таблице и на графике указано в UTC."
    )
    if not rows:
        st.info(
            "Новостей пока нет. Проверьте фильтры или отправьте пробную серию через скрипт запуска."
        )
        return
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Скорость записи")
        end = datetime.now(UTC).replace(microsecond=0)
        index = pd.date_range(end=end, periods=120, freq="s")
        mapping = {row["t"]: row["n"] for row in points}
        series = pd.DataFrame(
            {"Время": index, "Новостей": [mapping.get(t, 0) for t in index]}
        )
        trend = alt.Chart(series).encode(
            x=alt.X(
                "Время:T",
                scale=alt.Scale(type="utc"),
                axis=alt.Axis(format="%H:%M:%S", title=None, tickCount=5),
            ),
            y=alt.Y("Новостей:Q", title="новостей / с", axis=alt.Axis(tickMinStep=1)),
            tooltip=["Время:T", "Новостей:Q"],
        )
        st.altair_chart(
            (
                trend.mark_area(color="#16847b", opacity=0.14)
                + trend.mark_line(color="#16847b", strokeWidth=2.3)
            ).properties(height=205),
            use_container_width=True,
        )
    with right:
        st.subheader("Тематики")
        lookup = {r["category"]: r["n"] for r in counts}
        dist = pd.DataFrame(
            {"Категория": LABELS, "Новостей": [lookup.get(x, 0) for x in LABELS]}
        )
        chart = (
            alt.Chart(dist)
            .mark_bar(cornerRadiusEnd=5, size=22)
            .encode(
                y=alt.Y("Категория:N", sort=list(LABELS), title=None),
                x=alt.X("Новостей:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                color=alt.Color(
                    "Категория:N",
                    scale=alt.Scale(
                        domain=list(LABELS),
                        range=["#355db2", "#16847b", "#cf783d", "#8973bd"],
                    ),
                    legend=None,
                ),
                tooltip=["Категория:N", "Новостей:Q"],
            )
            .properties(height=205)
        )
        st.altair_chart(chart, use_container_width=True)
    st.subheader("Последние новости")
    table = pd.DataFrame(rows)
    table["Уверенность"] = table["Уверенность"].map(lambda p: f"{p:.1%}")
    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True,
        column_config={"Текст": st.column_config.TextColumn(width="large")},
    )
    with st.expander("Прочитать последние 5 новостей"):
        for item in rows[:5]:
            st.caption(
                f"{item['UTC']} · {item['Прогноз']} · {item['Модель']} · {item['Запуск']}"
            )
            st.text(item["Текст"])


def show_runs(conn):
    data = conn.execute("""
    SELECT run_id AS "Запуск",model AS "Модель",source AS "Источник",count(*) AS "Новостей",
    count(distinct worker) AS "Обработчиков",
    round(count(*)/nullif(extract(epoch FROM max(stored_at)-min(created_at)),0),2) AS "Записано/с",
    round((percentile_cont(.95) WITHIN GROUP (ORDER BY extract(epoch FROM (stored_at-created_at))*1000))::numeric,1) AS "p95, мс",
    round(avg(inference_ms)::numeric,2) AS "ML, мс/текст",
    to_char(max(stored_at) AT TIME ZONE 'UTC','DD.MM HH24:MI:SS') AS "Последняя запись UTC"
    FROM news_predictions GROUP BY run_id,model,source ORDER BY max(stored_at) DESC LIMIT 50""").fetchall()
    st.subheader("История запусков")
    st.caption(
        "Показаны все модели. Скорость включает паузы источника. Указано число обработчиков, записавших хотя бы один результат. Время ML усреднено по пакету."
    )
    if data:
        st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
    else:
        st.info("Запуски появятся после первой записи.")
    total = conn.execute("SELECT count(*) n FROM news_rejects").fetchone()["n"]
    st.caption(f"Ошибочных сообщений за всё время · {total}")


@st.fragment(run_every=3 if refresh else None)
def live():
    feed, comparison, experiments = st.tabs(["Лента", "Качество моделей", "Запуски"])
    with comparison:
        show_comparison()
    try:
        with connect() as conn:
            with feed:
                show_feed(conn)
            with experiments:
                show_runs(conn)
    except psycopg.Error as error:
        st.warning(
            f"База данных пока недоступна ({type(error).__name__}). Проверьте журнал writer."
        )


def show_comparison():
    st.subheader("Результаты на тестовой выборке")
    path = Path(os.getenv("MODEL_ROOT", "/models/nlp-v2")) / "metrics.json"
    try:
        metrics = json.loads(path.read_text(encoding="utf-8"))
        results = []
        for key, row in metrics["models"].items():
            results.append(
                {
                    "Модель": names[key],
                    "Accuracy": round(row["test"]["accuracy"], 4),
                    "Macro F1": round(row["test"]["macro_f1"], 4),
                    "CPU p95, мс": round(row["inference"]["single_p95_ms"], 2),
                    "Пакетный прогноз, текстов/с": round(
                        row["inference"]["batch_news_per_second"], 1
                    ),
                }
            )
        st.caption(
            f"Тестовая выборка · {metrics['protocol']['test_rows']} текстов. Скорость измерена при оценке модели без Kafka и PostgreSQL."
        )
        if results:
            st.dataframe(
                pd.DataFrame(results), use_container_width=True, hide_index=True
            )
        for key in MODELS:
            if key not in metrics["models"]:
                st.caption(names[key] + " · пока нет сохранённых метрик")
    except (OSError, ValueError, TypeError, KeyError):
        st.info(
            "Данные сравнения недоступны. Проверьте models/nlp-v2/metrics.json из третьего этапа."
        )


live()
