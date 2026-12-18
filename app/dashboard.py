# Дашборд для защиты проекта: данные, валидация, метрики 1m, порог уверенности, демо на тестовых днях,
# контракт инференса, проверка rd_value, старшие таймфреймы и определение разворота.
#
# Запуск из корня репозитория:
#   streamlit run app/dashboard.py
#
# Все разделы работают на файлах из Git (manifests/, reports/, fixtures/, demo/).
# Демо и кривая порога требуют демо-набор demo/predictions_test.csv.gz (см. src/demo/export_demo.py).
# Финальные веса моделей лежат в artifacts/; при отсутствии файла сервис возвращает диагностический отказ ERROR (MODEL_NOT_LOADED, signal=null).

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
    return DirectionInferenceService(ROOT / "artifacts" / "model_lgbm_1m.joblib", ROOT / "configs" / "config.yaml")


def service_threshold() -> float:
    return float(load_config().get("inference", {}).get("confidence_threshold", 0.55))


def apply_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    # Та же логика, что в DirectionInferenceService.predict_window: направленный класс
    # с уверенностью ниже порога заменяется на NEUTRAL. Порядок столбцов: [-1, 0, 1].
    best = probs.argmax(axis=1)
    weak = (best != 1) & (probs.max(axis=1) < threshold)
    best = np.where(weak, 1, best)
    return np.array([-1, 0, 1])[best]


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
    st.warning(
        "Позже проверка показала, что историческая колонка `rd_value` содержит информацию о будущих ценах. "
        "Поэтому метрики моделей с признаками `rd_value` завышены. Подробно - в разделе \"Проверка rd_value\"."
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
        "  -> порог           : подбор порога уверенности на val, test оценивается один раз\n"
        "  -> infer / API     : валидация окна, статусы OK/WARMUP/STALE/DUPLICATE/INVALID/ERROR,\n"
        "                       слабый направленный прогноз (уверенность < порога) -> NEUTRAL",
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
    honest = load_json("manifests/improved-1m.json")["test_metrics"]["safe"]
    tuned_1m = load_json("manifests/multi-timeframe-tuning.json")["timeframes"]["1m"]
    filtered = tuned_1m["test"]["best_filtered"]
    st.warning(
        f"Модель и бейзлайн Rule-based используют `rd_value`, а эта колонка содержит информацию о будущем. "
        f"Поэтому Macro F1 = {metrics['lightgbm']['macro_f1']:.4f} завышен. "
        f"Честная оценка - модель без `rd_value` (`safe`): Macro F1 = {honest['macro_f1']:.4f}."
    )
    cols = st.columns(3)
    cols[0].metric("LightGBM, без порога", f"{metrics['lightgbm']['macro_f1']:.4f}")
    cols[1].metric(
        f"LightGBM, порог {tuned_1m['selected']['val_best_threshold']}", f"{filtered['macro_f1']:.4f}",
        delta=f"{filtered['macro_f1'] - tuned_1m['test']['base_raw']['macro_f1']:+.4f}",
    )
    cols[2].metric("Без rd_value (честная оценка)", f"{honest['macro_f1']:.4f}")
    st.caption(
        "Метрики ниже на этой странице - для модели без порога уверенности. "
        "Влияние порога показано в разделе \"Порог уверенности\"."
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
        f"- Все метрики с `rd_value` завышены. Без `rd_value` модель дает Macro F1 = {honest['macro_f1']:.4f}: "
        f"это лучше бейзлайна Majority, но заметно хуже цифры на этой странице.\n"
        f"- Без порога модель часто дает направленный сигнал там, где по разметке NEUTRAL. "
        f"Состояние меняется на {lg['dynamics']['switch_rate']:.0%} баров, среднее состояние длится "
        f"{lg['dynamics']['avg_state_duration_bars']} бара.\n"
        f"- Порог уверенности {tuned_1m['selected']['val_best_threshold']} снижает долю переключений до "
        f"{filtered['dynamics']['switch_rate']:.0%} и поднимает Macro F1 до {filtered['macro_f1']:.4f}. "
        f"Сервис применяет порог из `configs/config.yaml` ({service_threshold()}).\n"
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
    c1, c2, c3 = st.columns([1, 1, 2])
    day = c1.selectbox("День", sorted(df["date"].unique()))
    sym = c2.selectbox("Инструмент", sorted(df.loc[df["date"] == day, "symbol"].unique()))
    threshold = c3.slider(
        "Порог уверенности", 0.0, 0.9, service_threshold(), 0.01,
        help="Направленный прогноз с уверенностью ниже порога заменяется на NEUTRAL. "
             "По умолчанию - порог сервиса из configs/config.yaml.",
    )
    sub = df[(df["date"] == day) & (df["symbol"] == sym)].sort_values("timestamp").copy()
    if sub.empty:
        st.warning("Нет данных для выбранного дня и инструмента")
        return
    # В демо-наборе pred_lgbm - прогноз без порога. Прогноз сервиса считаем здесь по вероятностям.
    sub["pred_lgbm_thr"] = apply_threshold(sub[["p_sell", "p_neutral", "p_buy"]].to_numpy(), threshold)

    dates = sub["date"].to_numpy()
    syms = sub["symbol"].to_numpy()
    cols = st.columns(4)
    models = (("LightGBM без порога", "pred_lgbm"), (f"LightGBM, порог {threshold:.2f}", "pred_lgbm_thr"),
              ("Rule-based", "pred_rule"))
    for col, (name, key) in zip(cols[:3], models):
        f1 = f1_score(sub["target"], sub[key], labels=[-1, 0, 1], average="macro", zero_division=0)
        dyn = compute_state_dynamics(sub[key].to_numpy(), dates, syms)
        col.metric(f"Macro F1, {name}", f"{f1:.3f}", help=f"Доля переключений: {dyn['switch_rate']:.1%}")
    dyn_true = compute_state_dynamics(sub["target"].to_numpy(), dates, syms)
    cols[3].metric("Переключений, разметка", f"{dyn_true['switch_rate']:.1%}")

    # Ставим строки на сетку с шагом 1 минута. Минуты без прогноза (разрывы, прогрев окна)
    # получают NaN, и линии не соединяют точки через пропуск.
    plot_df = sub.set_index("time").asfreq("1min").reset_index()

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.45, 0.25, 0.3],
        subplot_titles=("Цена close", "Состояние: разметка и прогнозы", "Вероятности LightGBM"),
    )
    fig.add_trace(go.Scatter(
        x=plot_df["time"], y=plot_df["close"], mode="lines", name="close", line=dict(color="#666666", width=2),
        hovertemplate="%{x|%H:%M}  close %{y}<extra></extra>", showlegend=False,
    ), row=1, col=1)
    state_strip(fig, plot_df, {
        "pred_rule": "Rule-based", "pred_lgbm": "LightGBM без порога",
        "pred_lgbm_thr": "LightGBM с порогом", "target": "Разметка",
    }, row=2)
    for key, cls in (("p_sell", -1), ("p_buy", 1)):
        fig.add_trace(go.Scatter(
            x=plot_df["time"], y=plot_df[key], mode="lines", name=f"P({CLASS_LABELS[cls]})",
            line=dict(color=CLASS_COLORS[cls], width=2),
            hovertemplate="%{x|%H:%M}  %{y:.2f}<extra>" + CLASS_LABELS[cls] + "</extra>",
        ), row=3, col=1)
    fig.add_hline(y=threshold, line=dict(color="#333333", width=1, dash="dash"), row=3, col=1)
    fig.update_yaxes(range=[0, 1], row=3, col=1)
    fig.update_layout(hovermode="x", legend=dict(orientation="h", y=-0.08))
    st.plotly_chart(style(fig, 640), width="stretch")
    st.caption(
        "Цвета состояний: красный - SELL_HOLD, серый - NEUTRAL, синий - BUY_HOLD. "
        "Пустые участки - минуты без прогноза (разрыв в данных). Пунктир - порог уверенности. "
        "Выделите участок мышью, чтобы увеличить его."
    )

    with st.expander("Таблица строк"):
        st.dataframe(
            sub[["time", "close", "rd_value", "target", "pred_lgbm", "pred_lgbm_thr",
                 "p_sell", "p_neutral", "p_buy", "pred_rule"]],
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
        st.error(
            "Файл модели artifacts/model_lgbm_1m.joblib не найден. Фиктивный сигнал NEUTRAL не формируется: "
            "валидные окна возвращают диагностический отказ ERROR (MODEL_NOT_LOADED, signal: null)."
        )
    else:
        st.success(
            f"Модель загружена: {service.model_version} (схема признаков: {service.feature_schema_version}). "
            f"Порог уверенности: {float(service.bundle.get('threshold', service.confidence_threshold))}."
        )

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
            "Уверенность": res.get("confidence"),
            "Порог сработал": {True: "да", False: "нет"}.get(res.get("filter_applied"), "-"),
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


# ---------------------------------------------------------------- Порог уверенности

TF_ORDER = ["1m", "5m", "15m", "1h", "4h", "1D"]


@st.cache_data
def threshold_curve(thresholds: tuple) -> pd.DataFrame:
    # Кривая по всему демо-набору: как Macro F1 и доля переключений зависят от порога
    df = load_demo().sort_values(["date", "symbol", "timestamp"])
    probs = df[["p_sell", "p_neutral", "p_buy"]].to_numpy()
    dates, syms = df["date"].to_numpy(), df["symbol"].to_numpy()
    rows = []
    for thr in thresholds:
        pred = apply_threshold(probs, thr)
        rows.append({
            "threshold": thr,
            "macro_f1": f1_score(df["target"], pred, labels=[-1, 0, 1], average="macro", zero_division=0),
            "switch_rate": compute_state_dynamics(pred, dates, syms)["switch_rate"],
            "directional_pct": float(np.mean(pred != 0) * 100),
        })
    return pd.DataFrame(rows)


def page_threshold() -> None:
    st.header("Порог уверенности")
    st.markdown(
        "Без порога модель часто дает направленный сигнал там, где по разметке NEUTRAL. "
        "Фильтр каузальный: если прогноз SELL или BUY и его вероятность ниже порога, сервис возвращает NEUTRAL. "
        "Фильтр использует только текущий прогноз, поэтому будущие бары не нужны."
    )
    tuning = load_json("manifests/multi-timeframe-tuning.json")
    st.markdown(f"Схема выбора: `{tuning['selection']}`. Порог сервиса: `{service_threshold()}`.")

    rows = []
    for tf in TF_ORDER:
        if tf not in tuning["timeframes"]:
            continue
        t = tuning["timeframes"][tf]
        sel, test = t["selected"], t["test"]
        for name, key in (("без порога", "best_raw"), (f"порог {sel['val_best_threshold']}", "best_filtered")):
            m = test[key]
            rows.append({
                "Таймфрейм": tf, "Конфиг": sel["config"], "Вариант": name, "Macro F1": m["macro_f1"],
                "F1 SELL": m["per_class_f1"]["-1"], "F1 NEUTRAL": m["per_class_f1"]["0"],
                "F1 BUY": m["per_class_f1"]["1"],
                "Доля направленных, %": round(100 - m["predicted_distribution_pct"]["0"], 2),
                "Доля переключений": m["dynamics"]["switch_rate"],
                "Ср. длительность, баров": m["dynamics"]["avg_state_duration_bars"],
            })
    table = pd.DataFrame(rows)

    st.subheader("Test: без порога и с порогом, выбранным на val")
    fig = go.Figure()
    is_thr = table["Вариант"].str.startswith("порог")
    for with_thr, color, name in ((False, "#9c9c9c", "без порога"), (True, "#00b894", "с порогом")):
        part = table[is_thr == with_thr]
        fig.add_bar(
            x=part["Таймфрейм"], y=part["Macro F1"], marker_color=color, name=name,
            text=[f"{v:.3f}" for v in part["Macro F1"]], textposition="outside",
            customdata=part["Вариант"], hovertemplate="%{x}, %{customdata}: %{y:.4f}<extra></extra>",
        )
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_yaxes(range=[0, 0.65], title="Macro F1")
    st.plotly_chart(style(fig, 320), width="stretch")
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(
        "Порог поднимает Macro F1 за счет класса NEUTRAL: F1 SELL и BUY почти не меняются. "
        "Все эти модели используют признаки rd_value, поэтому абсолютные значения завышены."
    )

    st.subheader("Зависимость от порога на демо-наборе 1m")
    if not DEMO_PATH.exists():
        st.info("Для кривой нужен демо-набор demo/predictions_test.csv.gz (см. раздел \"Демо\").")
        return
    curve = threshold_curve(tuple(np.round(np.arange(0.34, 0.81, 0.01), 2)))
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=curve["threshold"], y=curve["macro_f1"], name="Macro F1", line=dict(color="#00b894", width=2),
        hovertemplate="порог %{x}: Macro F1 %{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=curve["threshold"], y=curve["switch_rate"], name="Доля переключений",
        line=dict(color="#f47230", width=2), hovertemplate="порог %{x}: %{y:.1%}<extra></extra>",
    ), secondary_y=True)
    fig.add_vline(x=service_threshold(), line=dict(color="#333333", width=1, dash="dash"),
                  annotation_text=f"сервис: {service_threshold()}")
    fig.update_yaxes(title="Macro F1", secondary_y=False)
    fig.update_yaxes(title="Доля переключений", tickformat=".0%", secondary_y=True, showgrid=False)
    fig.update_xaxes(title="Порог уверенности")
    fig.update_layout(hovermode="x", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(style(fig, 360), width="stretch")
    st.caption(
        "Демо-набор - это часть test (10 инструментов). Порог выбран на val, "
        "поэтому кривая на test служит только иллюстрацией, а не способом выбора порога."
    )


# ---------------------------------------------------------------- Проверка rd_value

def page_rd_check() -> None:
    st.header("Проверка rd_value на утечку будущего")
    check = load_json("manifests/rd-value-check.json")
    imp = load_json("manifests/improved-1m.json")
    st.markdown(
        f"Скрипт `src/data/check_rd_value.py` считает корреляцию Спирмена между изменением `rd_value` "
        f"на минуте t и доходностью следующих минут. Даты: `{check['dates']}` (test не используется), "
        f"{check['minute_rows']:,} минутных строк.".replace(",", " ")
    )

    st.subheader("Корреляция по позиции минуты внутри бара 5m")
    corr = check["corr_drd_future_return_by_position_in_5m_bar"]
    positions = sorted(corr, key=int)
    lags = list(corr[positions[0]])
    z = np.array([[corr[p][lag] for lag in lags] for p in positions])
    # Корреляция бывает разного знака, поэтому шкала расходящаяся с нулем в центре
    lim = float(np.abs(z).max())
    fig = go.Figure(go.Heatmap(
        z=z, x=lags, y=[f"минута {p}" for p in positions], zmin=-lim, zmax=lim,
        colorscale=[[0, CLASS_COLORS[-1]], [0.5, "#f7f7f7"], [1, CLASS_COLORS[1]]],
        text=[[f"{v:+.3f}" for v in row] for row in z], texttemplate="%{text}",
        hovertemplate="%{y}, доходность %{x}: %{z:+.4f}<extra></extra>", colorbar=dict(title="rho"),
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="доходность минуты")
    st.plotly_chart(style(fig, 300), width="stretch")
    st.markdown(
        "Связь есть только у первой минуты бара 5m и только до конца этого бара (t+1 .. t+4). "
        "Каузальный индикатор так себя не ведет: он не знает, где закончится бар. "
        "Похоже, что `rd_value` в первой минуте бара уже учитывает цены всего бара."
    )

    bar = check["corr_drd_at_bar_start"]
    st.dataframe(pd.DataFrame([
        {"Бар": k, "Строк": v["rows"], "Корреляция с текущим баром": v["corr_same_bar"],
         "Корреляция со следующим баром": v["corr_next_bar"]}
        for k, v in bar.items()
    ]), hide_index=True, width="stretch")
    st.caption("Изменение rd_value в начале бара связано с доходностью этого же бара, но почти не связано со следующим.")

    st.subheader("Модели 1m с rd_value и без него")
    tm = imp["test_metrics"]
    fs = imp["feature_sets"]
    rows = []
    for key, name in (("full", "full (с rd_value)"), ("safe", "safe (без rd_value)")):
        m = tm[key]
        rows.append({
            "Модель": name, "Признаков": len(fs[key]), "Macro F1": m["macro_f1"],
            "F1 SELL": m["per_class_f1"]["-1"], "F1 NEUTRAL": m["per_class_f1"]["0"],
            "F1 BUY": m["per_class_f1"]["1"], "Точность направления": m["direction_accuracy"],
            "Доля переключений": m["dynamics"]["switch_rate"],
        })
    left, right = st.columns([1, 2])
    with left:
        fig = go.Figure(go.Bar(
            x=[r["Модель"] for r in rows], y=[r["Macro F1"] for r in rows],
            marker_color=["#9c9c9c", "#00b894"], text=[f"{r['Macro F1']:.4f}" for r in rows],
            textposition="outside", hovertemplate="%{x}: %{y:.4f}<extra></extra>",
        ))
        fig.update_yaxes(range=[0, 0.7], title="Macro F1 на test")
        st.plotly_chart(style(fig, 320), width="stretch")
    with right:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(
            f"- С `rd_value` точность направления равна {tm['full']['direction_accuracy']:.0%}. "
            f"Для минутного рынка это нереально высокое значение.\n"
            f"- Без `rd_value` точность направления падает до {tm['safe']['direction_accuracy']:.0%}, "
            f"а Macro F1 - до {tm['safe']['macro_f1']:.4f}. Эту оценку мы считаем честной.\n"
            f"- 16.12.2026 заказчик перевёл расчёт `rd_value` в API на завершённые интервалы, но исторические "
            f"октябрьские CSV не пересчитывались, а окончательность `rd_value` в v1 не гарантируется. "
            f"Поэтому онлайн-качество моделей с `rd_value` по этим данным оценить нельзя."
        )
    st.caption(f"Подбор: {imp['selection']}. Подробно: reports/improved-1m.md.")


# ---------------------------------------------------------------- Старшие таймфреймы

def page_multi_tf() -> None:
    st.header("Старшие таймфреймы (бонусная Часть 2)")
    mt = load_json("manifests/multi-timeframe.json")
    st.markdown(
        "Модуль `src/data/resample.py` собирает бары 5m, 15m, 1h, 4h и 1D из минутных свечей. "
        "Бар создается только из полного набора минут: интервал с разрывом отбрасывается. "
        f"Разметка та же, что для 1m (горизонт {mt['label_parameters']['horizon_bars']} баров), "
        f"сплит по датам: train `{mt['split']['train_dates']}`, test `{mt['split']['test_dates']}`."
    )

    tfs = mt["timeframes"]
    rows = []
    for tf in TF_ORDER:
        if tf not in tfs:
            continue
        t = tfs[tf]
        trained = t["status"] == "trained"
        rows.append({
            "Таймфрейм": tf, "Статус": "обучена" if trained else "мало данных",
            "Надежная оценка": ("да" if t.get("reliable") else "нет") if trained else "-",
            "Полных баров, %": t["complete_share_pct"], "Размеченных строк": t["labeled_rows"],
            "Test строк": t["split_sizes"]["test"],
            "Macro F1 LightGBM": t["test_metrics"]["lightgbm"]["macro_f1"] if trained else None,
            "Macro F1 Rule-based": t["test_metrics"]["rule_baseline"]["macro_f1"] if trained else None,
            "Macro F1 Majority": t["test_metrics"]["majority_baseline"]["macro_f1"] if trained else None,
        })
    table = pd.DataFrame(rows)

    trained = [r for r in rows if r["Статус"] == "обучена"]
    fig = go.Figure()
    for key, col in zip(MODEL_KEYS, ("Macro F1 Majority", "Macro F1 Rule-based", "Macro F1 LightGBM")):
        fig.add_bar(
            x=[r["Таймфрейм"] for r in trained], y=[r[col] for r in trained], name=MODEL_NAMES[key],
            marker_color=MODEL_COLORS[key], text=[f"{r[col]:.3f}" for r in trained], textposition="outside",
            hovertemplate=MODEL_NAMES[key] + " %{x}: %{y:.4f}<extra></extra>",
        )
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05)
    fig.update_yaxes(range=[0, 0.5], title="Macro F1 на test")
    st.subheader("Macro F1 на test по таймфреймам (без порога)")
    st.plotly_chart(style(fig, 340), width="stretch")
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(
        f"- Оценка считается надежной, если в test не меньше {mt['reliable_test_rows']:,} строк. "
        f"Для 1h в test только {tfs['1h']['split_sizes']['test']:,} строк за один день, "
        f"поэтому результат 1h ненадежен.\n".replace(",", " ")
        + "- Для 4h и 1D после разметки не осталось строк: окно из 64 баров и горизонт 10 баров "
        "не помещаются в 26 дней данных без разрывов.\n"
        "- LightGBM лучше обоих бейзлайнов на 5m и 15m. Важные признаки включают `rd_value`, "
        "поэтому эти метрики тоже завышены."
    )

    st.subheader("Подбор модели и порога для 5m и 15m")
    tuning = load_json("manifests/multi-timeframe-tuning.json")
    tf = st.radio("Таймфрейм", [k for k in ("5m", "15m") if k in tuning["timeframes"]], horizontal=True)
    t = tuning["timeframes"][tf]
    trials = pd.DataFrame(t["trials"]).rename(columns={
        "config": "Конфиг", "best_iteration": "Деревьев", "val_macro_f1_raw": "Val Macro F1 без порога",
        "val_best_threshold": "Лучший порог на val", "val_macro_f1_filtered": "Val Macro F1 с порогом",
    })
    st.dataframe(trials, hide_index=True, width="stretch")
    test = t["test"]
    cols = st.columns(3)
    cols[0].metric("Test: исходная модель", f"{test['base_raw']['macro_f1']:.4f}")
    cols[1].metric(f"Test: {t['selected']['config']}", f"{test['best_raw']['macro_f1']:.4f}",
                   delta=f"{test['best_raw']['macro_f1'] - test['base_raw']['macro_f1']:+.4f}")
    cols[2].metric(f"Test: {t['selected']['config']}, порог {t['selected']['val_best_threshold']}",
                   f"{test['best_filtered']['macro_f1']:.4f}",
                   delta=f"{test['best_filtered']['macro_f1'] - test['base_raw']['macro_f1']:+.4f}")
    st.caption(
        "Конфиг и порог выбраны по val, test оценивается один раз. "
        "Для онлайн-режима OnlineAggregator из src/data/resample.py копит закрытые минуты и отдает окно из 64 баров."
    )


# ---------------------------------------------------------------- Развороты

REVERSAL_EXPERIMENTS = [
    # (файл с результатами, основной вариант из сводного отчета)
    ("baseline", "hammer"),
    ("structure", "donchian_10"),
    ("divergence", "rd_divergence"),
    ("exhaustion", "range_2_volume_close"),
    ("mean_reversion", "vwap_z_2_rsi"),
    ("cusum", "cusum_4"),
    ("candlesticks", "engulfing"),
]
REVERSAL_MODEL_NAMES = {
    "lightgbm": "LightGBM", "catboost": "CatBoost", "xgboost": "XGBoost", "extra_trees": "Extra Trees",
    "sgd_logistic": "SGD Logistic", "candidate_catboost": "CatBoost (кандидаты)",
    "periodic_10": "periodic_10 (бейзлайн)", "rd_divergence": "rd_divergence (правило)",
}


@st.cache_data
def load_reversal_experiments() -> pd.DataFrame:
    rows = []
    for name, main_variant in REVERSAL_EXPERIMENTS:
        path = ROOT / "reports" / "reversal-experiments" / "results" / f"{name}.json"
        if not path.exists():
            continue
        res = json.loads(path.read_text(encoding="utf-8"))
        for variant, data in res["variants"].items():
            row = {"Эксперимент": res["experiment"]["title"], "Вариант": variant,
                   "Основной": "да" if variant == main_variant else "нет"}
            for direction, label in (("bullish", "бычий"), ("bearish", "медвежий")):
                # h2 - два бара 5m, то есть основной горизонт 10 минут
                # У правил без событий на test метрик нет, их оставляем пустыми
                h = data[direction]["splits"]["test"].get("h2") or {}
                row[f"N {label}"] = h.get("n", 0)
                row[f"Test дельта {label}, п.п."] = h.get("delta_pp")
            rows.append(row)
    return pd.DataFrame(rows)


def page_reversal() -> None:
    st.header("Определение разворота на 1m (бонусная Часть 3)")
    lbl = load_json("manifests/reversal-label-definition.json")
    stats = lbl["stats"]
    st.markdown(
        "Разворот - смена устойчивого состояния SELL_HOLD на BUY_HOLD (бычий) или обратно (медвежий). "
        "Событие ставится на экстремальную цену закрытия, с которой начинается новое состояние. "
        f"Метод: `{lbl['method']}`. Прогноз считается верным, если он приходит не позже чем через "
        f"{lbl['evaluation']['max_detection_lag_bars']} баров после события."
    )
    cols = st.columns(4)
    cols[0].metric("Событий", f"{stats['events']:,}".replace(",", " "))
    cols[1].metric("На 1000 строк", f"{stats['events_per_1000_valid_rows']:.1f}")
    cols[2].metric("Бычьих / медвежьих", f"{stats['bullish_events']:,} / {stats['bearish_events']:,}".replace(",", " "))
    cols[3].metric("Медиана подтверждения, баров", f"{stats['confirmation_lag_median_bars']:.0f}")

    st.subheader("Сравнение моделей на test (event F1)")
    cmp = load_json("manifests/reversal-model-comparison.json")
    rows = []
    for group in ("models", "baselines"):
        for key, val in cmp[group].items():
            t = val["test"]
            rows.append({
                "Модель": REVERSAL_MODEL_NAMES.get(key, key), "Тип": "модель" if group == "models" else "бейзлайн",
                "Precision": t["precision"], "Recall": t["recall"], "Event F1": t["f1"],
                "Медиана задержки, баров": t["lag_median_bars"], "Прогнозов": t["predictions"],
            })
    table = pd.DataFrame(rows).sort_values("Event F1", ascending=True)
    fig = go.Figure(go.Bar(
        x=table["Event F1"], y=table["Модель"], orientation="h",
        marker_color=np.where(table["Тип"] == "бейзлайн", "#f47230", "#257de0"),
        text=[f"{v:.3f}" for v in table["Event F1"]], textposition="outside",
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 0.8], title="Event F1 на test")
    st.plotly_chart(style(fig, 360), width="stretch")
    st.dataframe(table.sort_values("Event F1", ascending=False), hide_index=True, width="stretch")
    st.warning(
        f"{cmp['comparison']['conclusion']} Бейзлайн periodic_10 ставит сигнал каждые 10 баров. "
        "Он выигрывает за счет recall, потому что окно засчитывания 10 баров."
    )
    st.caption(
        f"Протокол: порог каждой модели выбран по event F1 на val, cooldown "
        f"{cmp['protocol']['prediction_cooldown_bars']} баров, допустимая задержка "
        f"{cmp['protocol']['max_detection_lag_bars']} баров. Направление разворота здесь не проверяется: "
        "сигнал засчитывается при любом событии в окне."
    )

    st.subheader("Влияние rd_value на модель разворотов")
    rows = []
    for name, path in (("LightGBM с rd_value", "reversal-model-manifest"),
                       ("LightGBM без rd_value", "reversal-model-no-rd-manifest")):
        m = load_json(f"manifests/{path}.json")
        t = m["event_metrics"]["test_lightgbm"]
        rows.append({
            "Модель": name, "Признаков": m["num_features"], "Порог": m["selection"]["threshold"],
            "Event precision": t["precision"], "Event recall": t["recall"], "Event F1": t["f1"],
            "Macro F1 по барам": m["per_bar_metrics"]["test_lightgbm"]["macro_f1"],
            "Разница с periodic_10": m["comparison_with_periodic"]["test_f1_gain"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Здесь сигнал засчитывается, только если направление разворота совпало с событием. "
        "Поэтому event F1 ниже, чем в сравнении моделей выше. rd_value пересчитан в датасете v1, "
        "поэтому offline-метрики с rd_value не доказывают онлайн-качество."
    )

    st.subheader("Простые правила разворота на 5m")
    exp = load_reversal_experiments()
    if exp.empty:
        st.info("Нет файлов reports/reversal-experiments/results/*.json")
    else:
        main_rows = exp[exp["Основной"] == "да"].drop(columns="Основной")
        fig = go.Figure()
        for direction, color in (("бычий", CLASS_COLORS[1]), ("медвежий", CLASS_COLORS[-1])):
            fig.add_bar(
                y=main_rows["Эксперимент"], x=main_rows[f"Test дельта {direction}, п.п."], orientation="h",
                name=direction, marker_color=color, customdata=main_rows["Вариант"],
                hovertemplate="%{y} (%{customdata}), " + direction + ": %{x:+.2f} п.п.<extra></extra>",
            )
        fig.add_vline(x=0, line=dict(color="#333333", width=1))
        fig.update_layout(barmode="group", bargap=0.25)
        fig.update_xaxes(title="Изменение вероятности разворота на test, п.п.")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style(fig, 380), width="stretch")
        st.caption(
            "Дельта - изменение вероятности разворота через 10 минут относительно свечей того же инструмента, "
            "дня и трендового контекста. Положительное значение - правило лучше случайного выбора."
        )
        with st.expander("Все варианты правил"):
            st.dataframe(exp, hide_index=True, width="stretch")
        st.markdown(
            "- Лучшее простое правило - дивергенция цены и `rd_value`: дельта положительна в обоих направлениях.\n"
            "- Слом структуры, истощение и CUSUM чаще соответствуют продолжению движения, а не развороту.\n"
            "- Отрицательные результаты сохранены в `reports/reversal-experiments/`."
        )

    st.subheader("Контракт reversal-инференса")
    reversal_contract()


def reversal_contract() -> None:
    model_path = ROOT / "artifacts" / "reversal_lgbm_1m.joblib"
    if not model_path.exists() or not FIXTURE_PATH.exists():
        st.info(
            "Модель artifacts/reversal_lgbm_1m.joblib не найдена. "
            "Сервис src/infer_reversal.py использует тот же вход [64][6] и тот же валидатор. "
            "Статусы WARMUP, STALE, INVALID и DUPLICATE возвращаются без вызова модели."
        )
        return
    from src.infer_reversal import ReversalInferenceService, run_reversal_inference

    service = ReversalInferenceService(model_path)
    base = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    rows = []
    for key, sc in SCENARIOS.items():
        validator = WindowValidator()
        payload = build_payload(base, key)
        res = run_reversal_inference(payload, validator, service)
        if sc.send_twice:
            res = run_reversal_inference(payload, validator, service)
        r = res[0]
        rows.append({
            "Сценарий": sc.title, "Ожидаемый статус": sc.expected_status, "Полученный статус": r["status"],
            "Совпадает": "да" if r["status"] == sc.expected_status else "нет",
            "Событие": r.get("event_label") or "нет", "Оценка": r.get("event_score"),
        })
    st.markdown(f"Модель: `{service.model_version}`, порог события: `{service.threshold}`.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


PAGES = {
    "1. Задача и данные": page_data,
    "2. Пайплайн и валидация": page_pipeline,
    "3. Результаты 1m": page_results,
    "4. Порог уверенности": page_threshold,
    "5. Демо на тестовых днях": page_demo,
    "6. Контракт инференса": page_contract,
    "7. Проверка rd_value": page_rd_check,
    "8. Старшие таймфреймы": page_multi_tf,
    "9. Развороты": page_reversal,
}


def main() -> None:
    st.set_page_config(page_title="MarketScreener direction-state 1m", layout="wide")
    st.sidebar.title("MarketScreener ML")
    st.sidebar.caption("Кейс 2: direction-state на 1m, старшие таймфреймы и развороты")
    choice = st.sidebar.radio("Раздел", list(PAGES))
    PAGES[choice]()


main()
