"""시즌 단위 전진 검증, 배당 시장과의 비교, 요소별 중요도 실측."""
import os

import numpy as np
from joblib import Parallel, delayed

from .data import LEAGUES
from .features import FEATURES, GROUPS
from .model import Model, logloss, outcome


def rps(p, y):
    o = np.eye(3)[y]
    return float((((p.cumsum(1) - o.cumsum(1))[:, :2]) ** 2).sum(1).mean() / 2)


def metrics(p, y):
    return {"n": int(len(y)), "acc": float((p.argmax(1) == y).mean()), "logloss": logloss(p, y), "rps": rps(p, y)}


def training_set(f, first=2005, leagues=LEAGUES):
    return f[f["div"].isin(leagues) & (f.season >= first)].reset_index(drop=True)


def _season(d, s, seed):
    """s 시즌 이전만으로 학습해 s 시즌을 예측."""
    rng = np.random.default_rng([seed, s])
    tr, te = d[d.season < s], d[d.season == s]
    mdl, y = Model().fit(tr), outcome(te)
    _, _, p, m = mdl.predict(te)
    odds = 1 / te[["oh", "od", "oa"]].to_numpy(float)
    b = np.tile(np.bincount(outcome(tr), minlength=3) / len(tr), (len(te), 1))
    top = m.reshape(len(te), -1).argmax(1)
    hit = ((top // m.shape[1] == te.hg) & (top % m.shape[1] == te.ag)).to_numpy()
    imp = {}
    for g, cols in GROUPS.items():  # 해당 요소만 경기 간에 뒤섞었을 때 나빠지는 정도
        v = []
        for _ in range(3):
            x = te[FEATURES].astype(float)
            x[cols] = x[cols].to_numpy()[rng.permutation(len(x))]
            v.append(logloss(mdl.predict(x)[2], y) - logloss(p, y))
        imp[g] = float(np.mean(v))
    return s, p, y, odds / odds.sum(1, keepdims=True), b, hit, imp


def backtest(d, first_test=2018, seed=0):
    runs = Parallel(n_jobs=max(1, (os.cpu_count() or 2) - 1))(
        delayed(_season)(d, s, seed) for s in range(first_test, int(d.season.max()) + 1))
    seasons = [{"season": s, **metrics(p, y), "exact": float(h.mean())} for s, p, y, _, _, h, _ in runs]
    p, y, q, b, h = (np.concatenate([r[i] for r in runs]) for i in range(1, 6))
    size = [len(r[2]) for r in runs]
    ok = ~np.isnan(q).any(1)
    cal = []
    for lo in np.arange(0, 1, 0.1):
        k = (p >= lo) & (p < lo + 0.1)
        if k.sum() >= 50:
            cal.append({"pred": float(p[k].mean()), "obs": float(np.eye(3)[y][k].mean()), "n": int(k.sum())})
    conf = [{"min": t, "n": int((p.max(1) >= t).sum()), "acc": float((p.argmax(1) == y)[p.max(1) >= t].mean())}
            for t in (0.4, 0.5, 0.6, 0.7)]
    return {"model": {**metrics(p, y), "exact": float(h.mean())}, "baseline": metrics(b, y),
            "same_matches": {"model": metrics(p[ok], y[ok]), "market": metrics(q[ok], y[ok])} if ok.any() else None,
            "seasons": seasons, "calibration": cal, "confidence": conf,
            "importance": {g: float(np.average([r[6][g] for r in runs], weights=size)) for g in GROUPS}}
