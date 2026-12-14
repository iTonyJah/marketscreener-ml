# Дашборд для защиты проекта: данные, валидация, метрики, демо на тестовых днях и контракт инференса.
#
# Запуск из корня репозитория:
#   streamlit run app/dashboard.py
#
# Разделы 1-3 и 5 работают только на файлах из Git (manifests/, fixtures/).
# Раздел 4 требует демо-набор demo/predictions_test.csv.gz (см. src/demo/export_demo.py).

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml
from plotly.subplots import make_subplots
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
# Streamlit запускает файл как скрипт, поэтому корень проекта добавляем в путь вручную
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.demo.scenarios import SCENARIOS, build_payload  # noqa: E402
from src.evaluate import compute_state_dynamics  # noqa: E402
from src.infer import DirectionInferenceService, run_inference  # noqa: E402
from src.service.validator import WindowValidator  # noqa: E402

DEMO_PATH = ROOT / "demo" / "predictions_test.csv.gz"
FIXTURE_PATH = ROOT / "fixtures" / "sample_window_1m.json"

# Классы образуют полярность (продажа - нейтрально - покупка), поэтому цвета расходящиеся:
# два полюса и серая середина. Подпись класса всегда дублирует цвет.
CLASS_LABELS = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
CLASS_COLORS = {-1: "#ec4647", 0: "#9c9c9c", 1: "#257de0"}
# Цвета моделей в фиксированном порядке (категориальная палитра, первые три слота)
MODEL_KEYS = ["majority_baseline", "rule_baseline", "lightgbm"]
MODEL_NAMES = {"majority_baseline": "Majority", "rule_baseline": "Rule-based", "lightgbm": "LightGBM"}
MODEL_COLORS = {"majority_baseline": "#257de0", "rule_baseline": "#f47230", "lightgbm": "#00b894"}
SPLIT_COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
SEQ_SCALE = [[0.0, "#f4f8fd"], [0.5, "#6aabf1"], [1.0, "#0e3d7e"]]


@st.cache_data
def load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


@st.cache_data
def load_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))


@st.cache_data
def load_demo() -> pd.DataFrame:
    df = pd.read_csv(DEMO_PATH)
    df["time"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df


@st.cache_resource
def get_service() -> DirectionInferenceService:
    return DirectionInferenceService(ROOT / "artifacts" / "model_lgbm_1m.joblib")


def style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="")
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- 1. Задача и данные

def page_data() -> None:
    st.header("Задача и данные")
    st.markdown(
        "Модель определяет состояние рынка (`direction-state`) на таймфрейме `1m` по окну из 64 свечей. "
        "Классы: `-1` SELL_HOLD, `0` NEUTRAL, `1` BUY_HOLD. Горизонт разметки - 10 баров."
    )

    ds = load_json("manifests/dataset-manifest.json")["summary"]
    cols = st.columns(4)
    cols[0].metric("Торговых дней", ds["total_days"])
    cols[1].metric("Инструментов", ds["unique_symbols"])
    cols[2].metric("Строк (минутных свечей)", f"{ds['total_rows']:,}".replace(",", " "))
    cols[3].metric("Разрывов > 1 мин", f"{ds['total_gaps_gt_1m']:,}".replace(",", " "))

    st.markdown(
        f"Период: `{ds['date_range']['first']}` - `{ds['date_range']['last']}`. "
        f"Нет данных за дни: {', '.join(ds['missing_october_dates'])}. "
        f"Дубликатов `(symbol, timestamp)`: {ds['duplicates_symbol_timestamp']}, пропусков нет."
    )

    lbl = load_json("manifests/label-definition.json")
    dist = lbl["stats"]["class_distribution_pct"]
    counts = lbl["stats"]["class_counts"]
    st.subheader("Распределение классов в разметке")
    fig = go.Figure()
    for k in (-1, 0, 1):
        fig.add_bar(
            x=[dist[str(k)]], y=["Доля, %"], orientation="h", name=CLASS_LABELS[k],
            marker_color=CLASS_COLORS[k], text=[f"{CLASS_LABELS[k]} {dist[str(k)]}%"],
            textposition="inside", insidetextanchor="middle",
            hovertemplate=f"{CLASS_LABELS[k]}: %{{x}}%<br>{counts[str(k)]:,} строк<extra></extra>",
        )
    fig.update_layout(barmode="stack", bargap=0.4, showlegend=False)
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    st.plotly_chart(style(fig, 160), width="stretch")
    st.caption(
        "Классы несбалансированы: NEUTRAL занимает 71%. Поэтому основная метрика - Macro F1, "
        "а модель обучается с class_weight='balanced'."
    )

    st.subheader("Правила защиты от утечек")
    st.markdown(
        "- Колонка `signal_barrier` не используется ни в признаках, ни в метках, ни в фильтрах.\n"
        "- Окно из 64 баров и горизонт метки не пересекают разрывы по времени и границы суток.\n"
        "- Признаки считаются только по прошлым и текущему закрытому бару. "
        "Тест проверяет совпадение offline и online расчета."
    )


# ---------------------------------------------------------------- 2. Пайплайн и валидация

def split_days() -> pd.DataFrame:
    ds = load_json("manifests/dataset-manifest.json")["summary"]
    cfg = load_config()["train"]
    first = date.fromisoformat(ds["date_range"]["first"])
    last = date.fromisoformat(ds["date_range"]["last"])
    missing = set(ds["missing_october_dates"])
    rows = []
    d = first
    while d <= last:
        s = d.isoformat()
        if s not in missing:
            part = "train" if s <= cfg["train_end_date"] else "val" if s <= cfg["val_end_date"] else "test"
            rows.append({"date": s, "split": part})
        d += timedelta(days=1)
    return pd.DataFrame(rows)


def page_pipeline() -> None:
    st.header("Пайплайн и схема валидации")
    st.code(
        "CSV (data/raw)\n"
        "  -> audit_dataset   : проверка схемы, разрывов, дубликатов\n"
        "  -> build_labels    : метки -1/0/1 по будущим 10 барам, без signal_barrier\n"
        "  -> feature_builder : 29 каузальных признаков по окну [64][6]\n"
        "  -> train           : LightGBM, сплит по датам, сравнение с бейзлайнами\n"
        "  -> infer / API     : валидация окна, статусы READY/WARMUP/STALE/DUPLICATE/INVALID",
        language="text",
    )

    days = split_days()
    split = load_json("manifests/model-manifest.json")["split"]
    sizes = {
        "train": f"{split['train_samples']:,}",
        "val": f"{split['val_samples']:,}",
        "test": f"{split['test_samples']:,}",
    }
    st.subheader("Временной сплит по календарным дням")
    fig = go.Figure()
    for part in ("train", "val", "test"):
        sub = days[days["split"] == part]
        fig.add_bar(
            x=sub["date"], y=[1] * len(sub), name=f"{part} ({len(sub)} дн., {sizes[part]} примеров)",
            marker_color=SPLIT_COLORS[part], hovertemplate="%{x}<extra>" + part + "</extra>",
        )
    fig.update_layout(bargap=0.15)
    fig.update_yaxes(visible=False)
    fig.update_xaxes(type="category", tickangle=-45)
    st.plotly_chart(style(fig, 220), width="stretch")
    st.caption(
        "Модель не видит дни из val и test при обучении. Val используется только для early stopping. "
        "Train в обучении взят подвыборкой 35% для скорости на CPU."
    )


# ---------------------------------------------------------------- 3. Результаты

def page_results() -> None:
    st.header("Результаты на тестовой выборке")
    mm = load_json("manifests/model-manifest.json")
    metrics = mm["test_metrics"]
    st.markdown(
        f"Тест: дни `{mm['split']['test_dates']}`, {mm['split']['test_samples']:,} примеров. "
        f"Версия модели: `{mm['model_version']}`."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Macro F1")
        fig = go.Figure(go.Bar(
            x=[MODEL_NAMES[k] for k in MODEL_KEYS],
            y=[metrics[k]["macro_f1"] for k in MODEL_KEYS],
            marker_color=[MODEL_COLORS[k] for k in MODEL_KEYS],
            text=[f"{metrics[k]['macro_f1']:.4f}" for k in MODEL_KEYS], textposition="outside",
            hovertemplate="%{x}: %{y:.4f}<extra></extra>",
        ))
        fig.update_yaxes(range=[0, 0.6])
        st.plotly_chart(style(fig), width="stretch")

    with right:
        st.subheader("F1 по классам")
        fig = go.Figure()
        for k in MODEL_KEYS:
            vals = [metrics[k]["per_class_f1"][str(c)] for c in (-1, 0, 1)]
            fig.add_bar(
                x=[CLASS_LABELS[c] for c in (-1, 0, 1)], y=vals, name=MODEL_NAMES[k],
                marker_color=MODEL_COLORS[k], text=[f"{v:.2f}" for v in vals], textposition="outside",
                hovertemplate=MODEL_NAMES[k] + " %{x}: %{y:.4f}<extra></extra>",
            )
        fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(style(fig), width="stretch")

    st.subheader("Матрицы ошибок (доля по строке: какой класс предсказан для истинного)")
    cols = st.columns(3)
    names = [CLASS_LABELS[c] for c in (-1, 0, 1)]
    for col, k in zip(cols, MODEL_KEYS):
        cm = np.array(metrics[k]["confusion_matrix"], dtype=float)
        norm = cm / cm.sum(axis=1, keepdims=True)
        fig = go.Figure(go.Heatmap(
            z=norm, x=names, y=names, colorscale=SEQ_SCALE, zmin=0, zmax=1, showscale=False,
            text=[[f"{v:.0%}" for v in row] for row in norm], texttemplate="%{text}",
            customdata=cm.astype(int),
            hovertemplate="истина %{y}<br>прогноз %{x}<br>%{text} (%{customdata:,} строк)<extra></extra>",
        ))
        fig.update_layout(title=MODEL_NAMES[k])
        fig.update_xaxes(title="прогноз")
        fig.update_yaxes(title="истина", autorange="reversed")
        col.plotly_chart(style(fig, 320), width="stretch")

    st.subheader("Сводная таблица")
    rows = []
    for k in MODEL_KEYS:
        m = metrics[k]
        rows.append({
            "Модель": MODEL_NAMES[k],
            "Macro F1": m["macro_f1"],
            "F1 SELL": m["per_class_f1"]["-1"],
            "F1 NEUTRAL": m["per_class_f1"]["0"],
            "F1 BUY": m["per_class_f1"]["1"],
            "Доля переключений": m["dynamics"]["switch_rate"],
            "Ср. длительность состояния, баров": m["dynamics"]["avg_state_duration_bars"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Топ-10 признаков (LightGBM split importance)")
    imp = mm["top_10_features_by_split_importance"]
    fig = go.Figure(go.Bar(
        x=list(imp.values())[::-1], y=list(imp.keys())[::-1], orientation="h",
        marker_color=MODEL_COLORS["lightgbm"], text=list(imp.values())[::-1], textposition="outside",
        hovertemplate="%{y}: %{x}<extra></extra>",
    ))
    st.plotly_chart(style(fig, 380), width="stretch")

    st.subheader("Ограничения")
    lg = metrics["lightgbm"]
    st.markdown(
        f"- LightGBM лучше обоих бейзлайнов по Macro F1, но точность (precision) классов SELL и BUY "
        f"около 0.29: модель часто дает направленный сигнал там, где по разметке NEUTRAL.\n"
        f"- Состояние меняется на {lg['dynamics']['switch_rate']:.0%} баров, среднее состояние длится "
        f"{lg['dynamics']['avg_state_duration_bars']} бара. Для торгового сигнала это слишком часто. "
        f"Нужна пост-фильтрация по уверенности и минимальной длительности.\n"
        f"- Данные покрывают только 26 дней октября 2026. Устойчивость на других периодах не проверена."
    )


# ---------------------------------------------------------------- 4. Демо на тестовых днях

def state_strip(fig: go.Figure, df: pd.DataFrame, columns: dict, row: int) -> None:
    # Дискретная шкала: -1 красный, 0 серый, 1 синий. Границы делят диапазон [-1, 1] на три равные части.
    scale = [
        [0.0, CLASS_COLORS[-1]], [1 / 3, CLASS_COLORS[-1]],
        [1 / 3, CLASS_COLORS[0]], [2 / 3, CLASS_COLORS[0]],
        [2 / 3, CLASS_COLORS[1]], [1.0, CLASS_COLORS[1]],
    ]
    z = np.vstack([df[c].to_numpy(dtype=float) for c in columns])
    names = np.array([CLASS_LABELS[c] for c in (-1, 0, 1)], dtype=object)
    text = np.full(z.shape, "нет прогноза", dtype=object)
    has_value = ~np.isnan(z)
    text[has_value] = names[(z[has_value] + 1).astype(int)]
    fig.add_trace(go.Heatmap(
        z=z, x=df["time"], y=list(columns.values()), zmin=-1, zmax=1, colorscale=scale,
        showscale=False, xgap=0, ygap=3, text=text,
        hovertemplate="%{y}<br>%{x|%H:%M}<br>%{text}<extra></extra>",
    ), row=row, col=1)


def page_demo() -> None:
    st.header("Демо: предсказания на тестовых днях")
    if not DEMO_PATH.exists():
        st.info(
            "Демо-набор не найден. Он создается на компьютере, где есть датасет и обученная модель:\n\n"
            "```\npython -m src.demo.export_demo --symbols 10\n```\n\n"
            f"Скрипт сохраняет файл `{DEMO_PATH.relative_to(ROOT).as_posix()}`."
        )
        return

    df = load_demo()
    st.caption(
        "Это воспроизведение исторических тестовых дней, а не поток в реальном времени. "
        "Каждая точка - прогноз по окну из 64 предыдущих баров."
    )
    c1, c2 = st.columns(2)
    day = c1.selectbox("День", sorted(df["date"].unique()))
    sym = c2.selectbox("Инструмент", sorted(df.loc[df["date"] == day, "symbol"].unique()))
    sub = df[(df["date"] == day) & (df["symbol"] == sym)].sort_values("timestamp")
    if sub.empty:
        st.warning("Нет данных для выбранного дня и инструмента")
        return

    dates = sub["date"].to_numpy()
    syms = sub["symbol"].to_numpy()
    cols = st.columns(4)
    for col, (name, key) in zip(cols[:2], (("LightGBM", "pred_lgbm"), ("Rule-based", "pred_rule"))):
        f1 = f1_score(sub["target"], sub[key], labels=[-1, 0, 1], average="macro", zero_division=0)
        col.metric(f"Macro F1, {name}", f"{f1:.3f}")
    dyn = compute_state_dynamics(sub["pred_lgbm"].to_numpy(), dates, syms)
    dyn_true = compute_state_dynamics(sub["target"].to_numpy(), dates, syms)
    cols[2].metric("Переключений, LightGBM", f"{dyn['switch_rate']:.1%}")
    cols[3].metric("Переключений, разметка", f"{dyn_true['switch_rate']:.1%}")

    # Ставим строки на сетку с шагом 1 минута. Минуты без прогноза (разрывы, прогрев окна)
    # получают NaN, и линии не соединяют точки через пропуск.
    plot_df = sub.set_index("time").asfreq("1min").reset_index()

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.5, 0.2, 0.3],
        subplot_titles=("Цена close", "Состояние: разметка и прогнозы", "Вероятности LightGBM"),
    )
    fig.add_trace(go.Scatter(
        x=plot_df["time"], y=plot_df["close"], mode="lines", name="close", line=dict(color="#666666", width=2),
        hovertemplate="%{x|%H:%M}  close %{y}<extra></extra>", showlegend=False,
    ), row=1, col=1)
    state_strip(fig, plot_df, {"pred_rule": "Rule-based", "pred_lgbm": "LightGBM", "target": "Разметка"}, row=2)
    for key, cls in (("p_sell", -1), ("p_buy", 1)):
        fig.add_trace(go.Scatter(
            x=plot_df["time"], y=plot_df[key], mode="lines", name=f"P({CLASS_LABELS[cls]})",
            line=dict(color=CLASS_COLORS[cls], width=2),
            hovertemplate="%{x|%H:%M}  %{y:.2f}<extra>" + CLASS_LABELS[cls] + "</extra>",
        ), row=3, col=1)
    fig.update_yaxes(range=[0, 1], row=3, col=1)
    fig.update_layout(hovermode="x", legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(style(fig, 640), width="stretch")
    st.caption(
        "Цвета состояний: красный - SELL_HOLD, серый - NEUTRAL, синий - BUY_HOLD. "
        "Пустые участки - минуты без прогноза (разрыв в данных). Выделите участок мышью, чтобы увеличить его."
    )

    with st.expander("Таблица строк"):
        st.dataframe(
            sub[["time", "close", "rd_value", "target", "pred_lgbm", "p_sell", "p_neutral", "p_buy", "pred_rule"]],
            hide_index=True, width="stretch",
        )


# ---------------------------------------------------------------- 5. Контракт инференса

def run_scenario(base: dict, key: str) -> list:
    sc = SCENARIOS[key]
    payload = build_payload(base, key)
    # Новый валидатор на каждый сценарий: так результат не зависит от прошлых нажатий
    validator = WindowValidator()
    result = run_inference(payload, validator, get_service())
    if sc.send_twice:
        result = run_inference(payload, validator, get_service())
    return result


def page_contract() -> None:
    st.header("Контракт инференса")
    service = get_service()
    if service.bundle is None:
        st.warning(
            "Файл модели artifacts/model_lgbm_1m.joblib не найден. Сервис работает в режиме заглушки "
            "и всегда возвращает NEUTRAL. Проверки контракта при этом работают так же."
        )
    else:
        st.success(f"Модель загружена: {service.model_version}")

    if not FIXTURE_PATH.exists():
        st.error("Нет файла fixtures/sample_window_1m.json. Запустите python -m src.data.make_fixtures")
        return
    base = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    item = base["items"][0]
    st.markdown(
        f"Базовое окно: реальный фрагмент `{item['symbol']}`, 64 x 6, "
        f"колонки `{', '.join(base['featureColumns'])}`. Каждый сценарий меняет в нем одно свойство."
    )

    st.subheader("Все сценарии")
    rows = []
    for key, sc in SCENARIOS.items():
        res = run_scenario(base, key)[0]
        rows.append({
            "Сценарий": sc.title,
            "Изменение": sc.description,
            "Ожидаемый статус": sc.expected_status,
            "Полученный статус": res["status"],
            "Совпадает": "да" if res["status"] == sc.expected_status else "нет",
            "Сигнал": res.get("direction_label") or "нет",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Один сценарий подробно")
    key = st.selectbox("Сценарий", list(SCENARIOS), format_func=lambda k: SCENARIOS[k].title)
    payload = build_payload(base, key)
    left, right = st.columns(2)
    with left:
        st.markdown("**Запрос** (первые 3 строки окна)")
        preview = json.loads(json.dumps(payload, default=str))
        preview["items"][0]["features"] = preview["items"][0]["features"][:3] + [
            f"... всего строк: {len(payload['items'][0]['features'])}"
        ]
        st.json(preview)
    with right:
        st.markdown("**Ответ сервиса**")
        st.json(run_scenario(base, key))
    st.caption("Тот же ответ дает HTTP API: POST /predict (uvicorn src.service.app:app).")


PAGES = {
    "1. Задача и данные": page_data,
    "2. Пайплайн и валидация": page_pipeline,
    "3. Результаты": page_results,
    "4. Демо на тестовых днях": page_demo,
    "5. Контракт инференса": page_contract,
}


def main() -> None:
    st.set_page_config(page_title="MarketScreener direction-state 1m", layout="wide")
    st.sidebar.title("MarketScreener ML")
    st.sidebar.caption("Кейс 2: direction-state на 1m")
    choice = st.sidebar.radio("Раздел", list(PAGES))
    PAGES[choice]()


main()
