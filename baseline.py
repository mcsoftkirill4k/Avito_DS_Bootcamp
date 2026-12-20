from audit import read
import csv
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

verts = ["Goods", "Realty", "Services", "Transport"]
mask = re.compile(r"<[^<>]{1,70}>|\\u[0-9a-fA-F]{4}")
number = r"\d+(?:(?:[.,]\d+)|(?:[ \xa0\u202f]\d{3}(?!\d)))*"
unit = r"(?:тыс(?:яч[аиу]?)?|млн|миллион(?:а|ов)?|лям(?:а|ов)?|мл|[ктkт])"
money = r"(?:₽|руб(?:лей|ля|ль)?|р|[pP]|\$|€)"
rx = re.compile(
    number
    + rf"(?:[ \xa0]*(?:т\.[ ]?р\.?|{unit}(?:\.?[ \xa0]*{money})?|{money})(?![а-яa-zё]))?",
    re.I,
)
words = re.compile(
    r"\b(?:миллион|лям|тысячу|сотку|полтора|полмиллиона|полтинник|десятку)(?: рублей)?\b",
    re.I,
)


def norm(s):
    return re.sub(r"\s+", " ", re.sub(number, "9", mask.sub(" ", s).lower()))


def candidates(d):
    for j, m in enumerate(d):
        if m["side"]:
            continue
        s = m["text"]
        clean = mask.sub(lambda m: " " * len(m[0]), s)
        for pat in [rx, words]:
            for a in pat.finditer(clean):
                if s[a.start() : a.end()] != a[0]:
                    continue
                yield j, a.start(), a.end(), a[0]


def build(rows):
    text = []
    X = []
    y = []
    ids = []
    spans = []
    for i, (_, v, d, t) in enumerate(rows):
        cand = list(candidates(d))
        for k, (j, left, r, p) in enumerate(cand):
            s = d[j]["text"]
            before = norm(s[:left])[-90:]
            after = norm(s[r:])[:90]
            prev = norm(d[j - 1]["text"])[-60:] if j else ""
            nxt = norm(d[j + 1]["text"])[:60] if j + 1 < len(d) else ""
            text.append(before + " @@@ " + after + " |prev " + prev + " |next " + nxt)
            digits = re.sub(r"\D", "", p)
            X.append(
                [
                    *(v == w for w in verts),
                    len(cand),
                    k,
                    len(cand) - 1 - k,
                    len(d),
                    j,
                    len(d) - j,
                    len(s),
                    left,
                    len(s) - r,
                    len(digits),
                    len(p),
                    float(digits[:12] or 0),
                    len(digits) - len(digits.rstrip("0")),
                    bool(re.search("[а-я₽$]", p, re.I)),
                    "." in p,
                    "," in p,
                    "?" in after[:4],
                    p in prev
                    if not digits
                    else any(p in m["text"] for m in d[:j] if m["side"]),
                    s[left - 1 : left].isalpha(),
                    s[r : r + 1].isalpha(),
                    sum(c[0] == j for c in cand),
                    bool(re.search(r"за\s*$", before)),
                    bool(
                        re.search(
                            r"торг|бюджет|забер|готов|отда|купл|могу|предлож|максим|уступ",
                            before + after,
                        )
                    ),
                    bool(
                        re.search(
                            r"^\s*(шт|см|кг|метр|м2|год|час|дн|мин|человек|:|%)", after
                        )
                    ),
                ]
            )
            y.append(p == t)
            ids.append(i)
            spans.append(p)
    return text, np.array(X, float), np.array(y), np.array(ids), np.array(spans)


def best(data, scores, ids, spans):
    b = np.zeros(len(data))
    pred = np.full(len(data), "NONE", object)
    for s, i, p in zip(scores, ids, spans):
        if s > b[i]:
            b[i] = s
            pred[i] = p
    return b, pred


def evaluate(data, b, p, threshold=None):
    result = {}
    metrics = []
    for v in verts:
        a = np.array([x[1] == v for x in data])
        t = np.array([x[3] for x in data])[a]
        T = sum(t != "NONE")

        def score(h):
            P = sum(b[a] >= h)
            C = sum((p[a] == t) & (b[a] >= h))
            return 2 * C / (P + T), int(P), int(T), int(C)

        h = (
            max(np.arange(0.20, 0.71, 0.025), key=lambda h: score(h)[0])
            if threshold is None
            else threshold[v]
        )
        result[v] = round(float(h), 3)
        f, P, T, C = score(result[v])
        metrics.append(f)
        print(v, result[v], P, T, C, round(f, 5))
    print("macro", np.mean(metrics), flush=True)
    return result


def main():
    train, val, test = map(read, ["train", "val", "test"])
    data = train + val + test
    text, X, y, ids, spans = build(data)
    n = sum(ids < len(train))
    print("candidates", n, len(y), flush=True)
    for v in verts:
        print(
            "val reachable",
            v,
            len(
                {
                    i
                    for i in ids[y]
                    if len(train) <= i < len(train) + len(val) and data[i][1] == v
                }
            ),
        )
    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=4,
        sublinear_tf=True,
        dtype=np.float32,
    )
    A = vec.fit_transform(text[:n])
    B = vec.transform(text[n:])
    linear = np.zeros(len(y))
    folds = list(
        GroupKFold(5).split(X[:n], y[:n], groups=[train[i][0] for i in ids[:n]])
    )
    for j, (tr, va) in enumerate(folds):
        lr = LogisticRegression(C=12, solver="liblinear", tol=0.001).fit(A[tr], y[tr])
        linear[va] = lr.decision_function(A[va])
        linear[n:] += lr.decision_function(B) / 5
        print("text fold", j, flush=True)
    features = np.column_stack([X, linear])
    score = np.zeros(len(y))
    for j, (tr, va) in enumerate(folds):
        clf = HistGradientBoostingClassifier(
            max_iter=140,
            max_leaf_nodes=15,
            l2_regularization=3,
            random_state=42,
            early_stopping=False,
        ).fit(features[tr], y[tr])
        score[va] = clf.predict_proba(features[va])[:, 1]
        score[n:] += clf.predict_proba(features[n:])[:, 1] / 5
    b, p = best(data, score, ids, spans)
    print("train threshold calibration")
    threshold = evaluate(train, b[: len(train)], p[: len(train)])
    print("validation P T C F1")
    evaluate(val, b[len(train) : -len(test)], p[len(train) : -len(test)], threshold)
    with open("answer.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "target_price"])
        for (cid, v, d, _), s, t in zip(test, b[-len(test) :], p[-len(test) :]):
            w.writerow([cid, t if s >= threshold[v] else "NONE"])
    np.savez(
        "validation.npz",
        score=b[len(train) : -len(test)],
        pred=p[len(train) : -len(test)].astype(str),
        threshold=[threshold[v] for _, v, _, _ in val],
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
