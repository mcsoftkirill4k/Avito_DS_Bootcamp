from .common import *
from catboost import CatBoostClassifier
from baseline import best, verts

sources = []
for number in ["span", "context", "focus", "large", "llm", "marker", "qwen"]:
    path = ROOT / number / "predictions.npz"
    if not path.exists():
        raise SystemExit(f"Complete test {number} first")
    data = np.load(path)
    assert np.array_equal(keys, data["keys"])
    sources.append((data["answers"], data["scores"]))
x, y, ids, spans = [], [], [], []
for i, (_, v, d, t) in enumerate(rows):
    options = [p[i] for p, s in sources]
    for price in sorted(set(options) - {"NONE"}):
        features = [int(v == w) for w in verts] + [
            len(price),
            options.count(price),
            len(d),
            sum(c.isdigit() for c in price),
        ]
        for p, s in sources:
            features.extend([int(p[i] == price), s[i], s[i] * int(p[i] == price)])
        x.append(features)
        y.append(int(price == t))
        spans.append(price)
        ids.append(i)
n = np.searchsorted(ids, len(stack_rows))
stack_fit, stack_stop = split(stack_rows, 0.2, 172)
fit_keys = {row[0] for row in stack_fit}
fit_mask = np.isin(keys[np.asarray(ids[:n])], list(fit_keys))
features, labels = np.asarray(x), np.asarray(y)
if __name__ == "__main__":
    model = CatBoostClassifier(
        iterations=1500,
        depth=6,
        eval_metric="Logloss",
        learning_rate=0.05,
        l2_leaf_reg=12,
        task_type="CPU",
        thread_count=4,
        verbose=25,
        allow_writing_files=False,
    )
    model.fit(
        features[:n][fit_mask],
        labels[:n][fit_mask],
        eval_set=(features[:n][~fit_mask], labels[:n][~fit_mask]),
        early_stopping_rounds=300,
        use_best_model=True,
    )
    model.save_model(str(OUT / "stack_depth6_1500.cbm"))
    report(*best(rows, model.predict_proba(x)[:, 1], ids, spans))
