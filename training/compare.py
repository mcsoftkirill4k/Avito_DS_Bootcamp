"""Compare the three tree implementations with the same features and split."""

from .stack import features, labels, n, fit_mask, ids, spans
from .common import rows, cal, validation, calibration, val, np
from baseline import best, evaluate
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
import lightgbm as lg
import xgboost as xg


def run():
    x, y = features[:n], labels[:n]
    params = dict(
        n_estimators=1500, max_depth=6, learning_rate=0.05, reg_lambda=12, n_jobs=3
    )
    models = [
        (
            CatBoostClassifier(
                iterations=1500,
                depth=6,
                learning_rate=0.05,
                l2_leaf_reg=12,
                verbose=False,
                allow_writing_files=False,
                thread_count=3,
            ),
            dict(early_stopping_rounds=300),
        ),
        (
            lg.LGBMClassifier(**params, num_leaves=31, verbosity=-1),
            dict(callbacks=[lg.early_stopping(300, verbose=False)]),
        ),
        (xg.XGBClassifier(**params, early_stopping_rounds=300), dict(verbose=False)),
    ]
    result = {}
    for model, kwargs in models:
        model.fit(
            x[fit_mask], y[fit_mask], eval_set=[(x[~fit_mask], y[~fit_mask])], **kwargs
        )
        result[type(model).__name__] = model.predict_proba(features)[:, 1]
    matrix = np.column_stack(list(result.values()))
    result["average"] = matrix.mean(axis=1)
    result["logistic"] = (
        LogisticRegression()
        .fit(matrix[:n][~fit_mask], y[~fit_mask])
        .predict_proba(matrix)[:, 1]
    )
    for name, p in result.items():
        scores, answers = best(rows, p, ids, spans)
        print(name, "calibration")
        h = evaluate(calibration, scores[cal], answers[cal])
        print(name, "val")
        evaluate(val, scores[validation], answers[validation], h)


if __name__ == "__main__":
    run()
