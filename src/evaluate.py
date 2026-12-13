# Metrics & baseline comparison (Task 4)

from typing import Dict
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

CLASSES = [-1, 0, 1]
CLASS_NAMES = ["SELL_HOLD (-1)", "NEUTRAL (0)", "BUY_HOLD (1)"]


def predict_majority_baseline(n_samples: int, majority_class: int = 0) -> np.ndarray:
    return np.full(n_samples, majority_class, dtype=np.int8)


def predict_rule_baseline(rd_last: np.ndarray, rd_zscore_30: np.ndarray) -> np.ndarray:
    """
    Простой интерпретируемый бейзлайн по индикатору rd_value и его z-score за 30 баров.
    """
    preds = np.zeros(len(rd_last), dtype=np.int8)
    preds[(rd_last > 0) & (rd_zscore_30 > 1.0)] = 1
    preds[(rd_last < 0) & (rd_zscore_30 < -1.0)] = -1
    return preds


def compute_state_dynamics(y_pred: np.ndarray, dates: np.ndarray, symbols: np.ndarray) -> Dict[str, float]:
    """
    Считает стабильность сигналов внутри непрерывных суточных рядов:
    - switch_rate: доля баров, где произошло переключение состояния
    - avg_state_duration_bars: средняя длительность удержания одного состояния
    """
    if len(y_pred) == 0:
        return {"switch_rate": 0.0, "avg_state_duration_bars": 0.0}

    switches = 0
    total_transitions = 0
    # Группируем по (date, symbol), чтобы не считать границу дня за переключение
    change_group = (dates[1:] != dates[:-1]) | (symbols[1:] != symbols[:-1])
    same_group_mask = ~change_group

    total_transitions = int(np.sum(same_group_mask))
    switches = int(np.sum((y_pred[1:] != y_pred[:-1]) & same_group_mask))

    switch_rate = switches / max(1, total_transitions)
    # Количество непрерывных сегментов = число смен групп + число переключений + 1
    num_segments = int(np.sum(change_group)) + switches + 1
    avg_duration = len(y_pred) / max(1, num_segments)

    return {
        "switch_rate": round(float(switch_rate), 4),
        "avg_state_duration_bars": round(float(avg_duration), 2),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: np.ndarray,
    symbols: np.ndarray,
    model_name: str,
) -> Dict:
    macro_f1 = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
    per_class_f1 = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()
    dynamics = compute_state_dynamics(y_pred, dates, symbols)

    dist = {
        str(c): round(float(np.mean(y_pred == c) * 100), 2)
        for c in CLASSES
    }

    report_str = classification_report(
        y_true, y_pred, labels=CLASSES, target_names=CLASS_NAMES, digits=4, zero_division=0
    )

    return {
        "model_name": model_name,
        "samples": int(len(y_true)),
        "macro_f1": round(macro_f1, 4),
        "per_class_f1": {
            "-1": round(float(per_class_f1[0]), 4),
            "0": round(float(per_class_f1[1]), 4),
            "1": round(float(per_class_f1[2]), 4),
        },
        "predicted_distribution_pct": dist,
        "confusion_matrix": cm,
        "dynamics": dynamics,
        "text_report": report_str,
    }
