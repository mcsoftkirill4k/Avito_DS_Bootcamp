"""Обучение арбитра на расхождениях и выбор трёх порогов."""

from itertools import product
import numpy as np
from catboost import CatBoostClassifier


def fit(train_x, qwen_correct, calibration_x, base, qwen, target):
    """train_x содержит только расхождения Realty и Services.
    В калибровке нужны все Services, включая совпавшие ответы.
    Порядок признаков совпадает с веткой Services в predict.py.
    """
    model = CatBoostClassifier(
        iterations=200,
        depth=3,
        learning_rate=0.04,
        l2_leaf_reg=12,
        verbose=False,
        thread_count=4,
        allow_writing_files=False,
    )
    model.fit(train_x, qwen_correct)
    prob = model.predict_proba(calibration_x)[:, 1]
    base, qwen, target = map(np.asarray, (base, qwen, target))
    kind = np.where(base == "NONE", 0, np.where(qwen == "NONE", 1, 2))
    grid = (
        1.01,
        0.98,
        0.95,
        0.92,
        0.9,
        0.88,
        0.85,
        0.82,
        0.8,
        0.78,
        0.75,
        0.72,
        0.7,
        0.68,
        0.65,
        0.62,
        0.6,
        0.58,
        0.55,
        0.52,
        0.5,
    )

    def objective(h):
        switch = (base != qwen) & (prob >= np.asarray(h)[kind])
        prediction = np.where(switch, qwen, base)
        correct = np.sum((target != "NONE") & (prediction == target))
        f1 = (
            2
            * correct
            / max(1, np.sum(target != "NONE") + np.sum(prediction != "NONE"))
        )
        return f1, -int(switch.sum())

    return model, max(product(grid, repeat=3), key=objective)
