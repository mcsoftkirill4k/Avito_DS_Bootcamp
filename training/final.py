"""Fit the two decision models on the second, held-out part of meta."""

from .common import (
    ROOT,
    OUT,
    rows,
    keys,
    cal,
    validation,
    stack_rows,
    meta,
    np,
    json,
    report,
)
from baseline import verts
from train_arbiter import fit
from catboost import CatBoostClassifier


def load(stage, filename="predictions.npz"):
    result = np.load(ROOT / stage / filename)
    assert np.array_equal(result["keys"], keys)
    return result


v = np.array([r[1] for r in rows])
truth = np.array([r[3] for r in rows])
idx = np.arange(len(rows))
train = (idx >= len(stack_rows)) & (idx < len(meta))
stack = load("stack")
cut = json.loads((ROOT / "stack/thresholds.json").read_text())
base = np.where(
    stack["scores"] >= np.array([cut[w] for w in v]), stack["answers"], "NONE"
)
bert = load("span")
q = load("qwen")["answers"]
roles = load("roles", "roles.npz")["scores"]
out = base.astype(object)
X = np.array(
    [
        [w == "Services", a == "NONE", b == "NONE", len(a), len(b), *r, len(row[2])]
        for w, a, b, r, row in zip(v, base, q, roles, rows)
    ],
    float,
)
tr = train & np.isin(v, ["Realty", "Services"]) & (base != q)
ca = (v == "Services") & (idx >= cal.start) & (idx < cal.stop)
if len(np.unique(q[tr] == truth[tr])) == 2:
    model, h = fit(X[tr], q[tr] == truth[tr], X[ca], base[ca], q[ca], truth[ca])
    model.save_model(str(OUT / "services.cbm"))
    (OUT / "cuts.json").write_text(json.dumps(h))
    kind = np.where(base == "NONE", 0, np.where(q == "NONE", 1, 2))
    take = (v == "Services") & (model.predict_proba(X)[:, 1] >= np.array(h)[kind])
    out[take] = q[take]
else:
    print("Too few disagreement classes, keeping base for Services")
features = []
ids = []
choices = []
for i, w in enumerate(v):
    proposals = [base[i], bert["answers"][i], q[i]]
    for s in dict.fromkeys(proposals):
        ids.append(i)
        choices.append(s)
        features.append(
            [
                *(s == p for p in proposals),
                s == "NONE",
                len(s),
                bert["scores"][i],
                len(rows[i][2]),
                *(w == k for k in verts),
            ]
        )
ids = np.array(ids)
choices = np.array(choices)
features = np.array(features, float)
model = CatBoostClassifier(
    iterations=350,
    depth=4,
    learning_rate=0.04,
    random_seed=42,
    verbose=False,
    allow_writing_files=False,
)
mask = train[ids]
model.fit(features[mask], choices[mask] == truth[ids[mask]])
model.save_model(str(OUT / "goods_transport.cbm"))
scores = model.predict_proba(features)[:, 1]
for i, (l, r) in enumerate(
    zip(np.searchsorted(ids, idx), np.searchsorted(ids, idx + 1))
):
    if v[i] in ("Goods", "Transport"):
        j = l + scores[l:r].argmax()
        if scores[j] - scores[l] >= {"Goods": 0.25, "Transport": 0.05}[v[i]]:
            out[i] = choices[j]
report((out != "NONE").astype(float), out, {w: 0.5 for w in verts})
