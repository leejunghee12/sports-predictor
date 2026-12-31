"""승패로 갈리는 종목(농구·하키·야구·미식축구·사용자 추가 종목) 공통 예측 엔진."""
import collections
import copy
import json
import math
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import nbinom, norm, poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import espn
from .model import logloss, pool
from .names import ko
from .teams import josa

GROUPS = {"elo": ["elo"], "rating": ["slow", "fast"], "form": ["f5", "f10"], "venue": ["home_res", "away_res", "neutral"],
          "h2h": ["h2h"], "schedule": ["rest", "b2b_h", "b2b_a", "load"], "starter": ["starter"]}
FEATURES = [f for g in GROUPS.values() for f in g]
TOTAL = ["t_slow", "t_fast", "t_starter", "post"]
GROUP_KO = {"elo": "팀 전력(Elo)", "rating": "공격·수비 효율", "form": "최근 경기력", "venue": "홈·원정 성향",
            "h2h": "상대 전적", "schedule": "체력·일정", "starter": "선발 선수"}


class Team:
    def __init__(self):
        self.elo, self.season = 1500.0, None
        self.r = [[0.0, 0.0], [0.0, 0.0]]  # [느림, 빠름] x [득점, 실점]
        self.res, self.log = collections.deque(maxlen=10), collections.deque(maxlen=5)
        self.days = collections.deque(maxlen=8)
        self.v = [0.0, 0.0]


class State:
    def __init__(self, sp):
        self.sp, self.t, self.p, self.h2h, self.mu = sp, {}, {}, {}, None

    def team(self, n, season):
        t = self.t.setdefault(n, Team())
        if t.season != season:
            if t.season is not None:
                t.elo += 0.3 * (1500 - t.elo)
                t.r = [[x * 0.7 for x in r] for r in t.r]
                t.v = [x * 0.7 for x in t.v]
            t.season = season
        return t

    def starter(self, n):
        s, c = self.p.get(n, (0.0, 0))
        return s / (c + 12)  # 표본이 적으면 평균(0)으로 수축

    def exp(self, h, a, i):
        return self.mu[0] + h.r[i][0] + a.r[i][1], self.mu[1] + a.r[i][0] + h.r[i][1]

    def features(self, m):
        if self.mu is None:
            self.mu = [m.hs, m.as_]
        h, a = self.team(m.home, m.season), self.team(m.away, m.season)
        s, f = self.exp(h, a, 0), self.exp(h, a, 1)
        avg = lambda t, n: float(np.mean(list(t.res)[-n:])) if t.res else 0.0
        rest = lambda t: min((m.day - t.days[-1]).days, 7) if t.days else 7
        load = lambda t: sum((m.day - d).days <= 7 for d in t.days)
        hh, sg = self.h2h.get(tuple(sorted((m.home, m.away))), ()), 1 if m.home < m.away else -1
        ph, pa = self.starter(m.hp), self.starter(m.ap)
        return {"elo": (h.elo - a.elo) / 100, "slow": s[0] - s[1], "fast": f[0] - f[1],
                "f5": avg(h, 5) - avg(a, 5), "f10": avg(h, 10) - avg(a, 10),
                "home_res": h.v[0], "away_res": a.v[1], "neutral": m.neutral, "h2h": sg * sum(hh) / (len(hh) + 6),
                "rest": rest(h) - rest(a), "b2b_h": int(rest(h) <= 1), "b2b_a": int(rest(a) <= 1), "load": load(h) - load(a),
                "starter": pa - ph, "t_slow": sum(s), "t_fast": sum(f), "t_starter": ph + pa, "post": m.post}

    def update(self, m):
        h, a = self.team(m.home, m.season), self.team(m.away, m.season)
        e = 1 / (1 + 10 ** (-(h.elo + (0 if m.neutral else 40) - a.elo) / 400))
        s, d = 1.0 if m.hs > m.as_ else 0.5 if m.hs == m.as_ else 0.0, m.hs - m.as_
        fav = (h.elo - a.elo) * (1 if d > 0 else -1)
        k = self.sp.k * math.log1p(abs(d)) * 2.2 / (2.2 + 0.001 * fav) * (s - e)
        h.elo, a.elo = h.elo + k, a.elo - k
        eh, ea = self.exp(h, a, 0)
        for n, o in ((m.ap, m.hs - eh), (m.hp, m.as_ - ea)):  # 선발이 상대에게 기대보다 더 내준 점수
            if n:
                q, c = self.p.get(n, (0.0, 0))
                self.p[n] = (q * 0.985 + o, c * 0.985 + 1)
        for i, lr in enumerate(self.sp.lr):
            eh, ea = self.exp(h, a, i)
            for t, j, o in ((h, 0, m.hs - eh), (a, 1, m.hs - eh), (a, 0, m.as_ - ea), (h, 1, m.as_ - ea)):
                t.r[i][j] += lr * o
        self.mu[0] += 0.002 * (m.hs - self.mu[0])
        self.mu[1] += 0.002 * (m.as_ - self.mu[1])
        h.res.append(s - e)
        a.res.append(e - s)
        h.v[0] += 0.05 * (s - e - h.v[0])
        a.v[1] += 0.05 * (e - s - a.v[1])
        key, sg = tuple(sorted((m.home, m.away))), 1 if m.home < m.away else -1
        self.h2h.setdefault(key, collections.deque(maxlen=8)).append(sg * (s - e))
        for t, x, y in ((h, m.hs, m.as_), (a, m.as_, m.hs)):
            t.days.append(m.day)
            t.log.append((int(x), int(y)))


def build(res, sp):
    st, rows = State(sp), []
    for m in res.itertuples(index=False):
        rows.append(st.features(m))
        st.update(m)
    x = pd.DataFrame(rows)
    return pd.concat([res.drop(columns=[c for c in x if c in res]), x], axis=1), st


def two(p):
    return np.stack([p, 1 - p], 1)


class Model:
    """점수차 회귀 + 로지스틱 + 부스팅. 무승부는 승패 학습에서 뺀다."""

    def _fit(self, d):
        w = d[d.hs != d.as_]
        y = (w.hs < w.as_).astype(int)  # 0 홈 승, 1 원정 승
        self.mg = make_pipeline(StandardScaler(), Ridge(10)).fit(d[FEATURES], d.hs - d.as_)
        self.tt = make_pipeline(StandardScaler(), Ridge(10)).fit(d[TOTAL], d.hs + d.as_)
        self.sd = float((d.hs - d.as_ - self.mg.predict(d[FEATURES])).std())
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=1000)).fit(w[FEATURES], y)
        self.gb = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=100, max_leaf_nodes=6, min_samples_leaf=150,
                                                 l2_regularization=5, random_state=0).fit(w[FEATURES], y)

    def _base(self, x):
        return [two(norm.cdf(self.mg.predict(x) / self.sd)), self.lr.predict_proba(x), self.gb.predict_proba(x)]

    def fit(self, d):
        ss = sorted(d.season.unique())
        old = d.season < ss[-2] if len(ss) > 2 else pd.Series(np.arange(len(d)) < 0.7 * len(d), d.index)
        va = d[~old & (d.hs != d.as_)]
        self._fit(d[old])
        ps, y = self._base(va[FEATURES]), (va.hs < va.as_).to_numpy(int)
        self.w = minimize(lambda w: logloss(pool(ps, w), y) + 1e-3 * np.sum((w - 1 / 3) ** 2), np.ones(3) / 3, bounds=[(0, 1.5)] * 3).x
        self._fit(d)
        r = d.hs + d.as_
        self.disp = max(float((r - self.tt.predict(d[TOTAL])).var() / r.mean()), 1.0)
        return self

    def predict(self, d):
        """(승패 확률, 홈 기대점수, 원정 기대점수). 점수차는 최종 확률과 일치하게 맞춘다."""
        p = pool(self._base(d[FEATURES]), self.w)
        m, t = self.sd * norm.ppf(np.clip(p[:, 0], 0.001, 0.999)), self.tt.predict(d[TOTAL])
        return p, np.maximum((t + m) / 2, 0.3), np.maximum((t - m) / 2, 0.3)

    def contributions(self, x):
        return self.mg[0].transform(x[FEATURES]) * self.mg[1].coef_


def grid(h, a, disp, n=31):
    """저득점 종목의 점수표. 분산이 평균보다 크면 음이항, 아니면 포아송."""
    f = lambda m: poisson.pmf(np.arange(n), m) if disp < 1.02 else nbinom.pmf(np.arange(n), m / (disp - 1), 1 / disp)
    return np.outer(f(h), f(a))


def series(q, i, j, n):
    """세트를 q 확률로 이기는 팀이 i:j에서 n세트를 먼저 딸 확률."""
    if i >= n or j >= n:
        return float(i >= n)
    return q * series(q, i + 1, j, n) + (1 - q) * series(q, i, j + 1, n)


def set_prob(p, n):
    """경기 승리 확률이 p가 되는 세트 승리 확률."""
    return brentq(lambda q: series(q, 0, 0, n) - p, 0, 1)


def score(sp, p, h, a, disp):
    """우세 팀과 어긋나지 않는 예상 스코어."""
    if sp.sets:
        q = set_prob(max(p, 1 - p), sp.sets)
        k = max(range(sp.sets), key=lambda k: math.comb(sp.sets - 1 + k, k) * (1 - q) ** k)
        return [sp.sets, k] if p >= 0.5 else [k, sp.sets]
    if sp.count:
        g, i = grid(h, a, disp), np.arange(31)
        g = np.where((i[:, None] > i) if p >= 0.5 else (i[:, None] < i), g, 0)
        x, y = np.unravel_index(g.argmax(), g.shape)
        return [int(x), int(y)]
    x, y = round(h), round(a)
    if x == y:
        x, y = (x + 1, y) if p >= 0.5 else (x, y + 1)
    return [int(x), int(y)]


def live(sp, o, played, hs, as_, sd, disp):
    """경기 중 홈 승리 확률. played는 지난 시간(분·이닝). 동점이면 경기 전 확률로 연장을 나눈다."""
    if sp.sets:
        return series(set_prob(o["p"], sp.sets), hs, as_, sp.sets)
    f = 1 - min(max(played / sp.length, 0), 1)
    d = hs - as_
    if f == 0:
        return 1.0 if d > 0 else 0.0 if d < 0 else 0.5 + (o["p"] - 0.5) / 2
    if sp.count:
        g, i = grid(o["h"] * f, o["a"] * f, disp), np.arange(31)
        e = i[:, None] - i + d
        g = g / g.sum()
        return float(g[e > 0].sum() + g[e == 0].sum() * (0.5 + (o["p"] - 0.5) / 2))
    return float(norm.cdf((d + (o["h"] - o["a"]) * f) / (sd * math.sqrt(f))))


def metrics(p, y):
    return {"n": int(len(y)), "acc": float((p.argmax(1) == y).mean()), "logloss": logloss(p, y)}


def backtest(f, tests=6, seed=0, own=None):
    """시즌별 전진 검증. 한 시즌을 그 이전 시즌만으로 학습해 예측한다. own을 주면 채점은 그 종목만 한다."""
    ss = sorted(f.season.unique())
    if own is None:
        f = f[f.season > ss[0]]
    else:  # 자료가 두세 시즌뿐인 종목: 첫 4주만 버리고 둘째 시즌부터 채점
        f, ss = f[f.day >= f.day.min() + pd.Timedelta(days=28)], ss[:1] * 2 + ss
    out = []
    for s in [s for s in ss[3:] if s in ss[-tests:]]:
        rng = np.random.default_rng([seed, int(s)])
        te = f[(f.season == s) & (f.hs != f.as_) & (True if own is None else f.code == own)].reset_index(drop=True)
        tr = f[f.season < s]
        mdl, y = Model().fit(tr), (te.hs < te.as_).to_numpy(int)
        p, h, a = mdl.predict(te)
        imp = {}
        for g, cols in GROUPS.items():
            v = []
            for _ in range(3):
                x = te.copy()
                x[cols] = te[cols].to_numpy()[rng.permutation(len(te))]
                v.append(logloss(mdl.predict(x)[0], y) - logloss(p, y))
            imp[g] = float(np.mean(v))
        b = (tr.hs > tr.as_).sum() / (tr.hs != tr.as_).sum()
        out.append((int(s), p, y, two(np.full(len(y), b)), np.abs(h - a - te.hs + te.as_), np.abs(h + a - te.hs - te.as_), imp))
    if not out:
        return None
    p, y, b, em, et = (np.concatenate([o[i] for o in out]) for i in range(1, 6))
    cal = []
    for lo in np.arange(0, 1, 0.1):
        k = (p[:, 0] >= lo) & (p[:, 0] < lo + 0.1)
        if k.sum() >= 40:
            cal.append({"pred": float(p[k, 0].mean()), "obs": float((y[k] == 0).mean()), "n": int(k.sum())})
    n = [len(o[2]) for o in out]
    mx = p.max(1)
    return {"model": metrics(p, y), "baseline": metrics(b, y), "margin_mae": float(em.mean()), "total_mae": float(et.mean()),
            "seasons": [{"season": o[0], **metrics(o[1], o[2])} for o in out], "calibration": cal,
            "confidence": [{"min": t, "n": int((mx >= t).sum()), "acc": float((p.argmax(1) == y)[mx >= t].mean())} for t in (0.6, 0.7, 0.8) if (mx >= t).sum() >= 50],
            "importance": {g: float(np.average([o[6][g] for o in out], weights=n)) for g in GROUPS}}


def form(log):
    w, d = sum(x > y for x, y in log), sum(x == y for x, y in log)
    return f"{w}승 {len(log) - w - d}패" + (f" {d}무" if d else "")


def predict(code, sp, mdl, st, todo, inj):
    if todo.empty:
        return []
    st, rows = copy.deepcopy(st), []
    for m in todo.itertuples(index=False):
        rows.append(st.features(m))
        for t in (m.home, m.away):  # 앞선 예정 경기도 휴식일 계산에 넣는다
            st.t[t].days.append(m.day)
    x = pd.DataFrame(rows)
    p, h, a = mdl.predict(x)
    con = mdl.contributions(x)
    out = []
    for i, m in enumerate(todo.itertuples(index=False)):
        c = dict(zip(FEATURES, con[i]))
        dr = sorted(((g, float(sum(c[k] for k in cols))) for g, cols in GROUPS.items()), key=lambda t: -abs(t[1]))
        o = {"sport": code, "id": m.id, "start": m.start.isoformat(), "season": int(m.season), "home": m.home, "away": m.away,
             "home_ko": ko(m.home), "away_ko": ko(m.away), "p": float(p[i, 0]), "z": float(norm.ppf(np.clip(p[i, 0], 0.001, 0.999))), "h": float(h[i]), "a": float(a[i]),
             "score": score(sp, p[i, 0], h[i], a[i], mdl.disp), "drivers": dr, "starters": [m.hp, m.ap] if sp.starter else None,
             "lead": lead(rows[i], *(sum(x > y for x, y in st.t[t].log) if t in st.t else 0 for t in (m.home, m.away))),
             "form": [form(st.t[t].log) if t in st.t and st.t[t].log else "기록 없음" for t in (m.home, m.away)],
             "b2b": [int(x.b2b_h[i]), int(x.b2b_a[i])], "post": int(m.post),
             "inj": [[j for j in inj.get(t, []) if j["status"] != "Active"] for t in (m.home, m.away)]}
        o["comment"] = comment(sp, o)
        del o["lead"]
        out.append(o)
    return out


def lead(x, wh, wa):
    """요소별로 실제 기록이 앞선 쪽(+ 홈, - 원정, 0 엇갈림). 계수 방향만 보고 사실과 다른 멘트를 하지 않기 위한 값."""
    f = np.sign([x["f5"], x["f10"], wh - wa])
    return {"elo": x["elo"], "rating": x["slow"] + x["fast"], "form": f[0] if (f == f[0]).all() else 0,
            "venue": x["home_res"] - x["away_res"], "h2h": x["h2h"], "schedule": x["rest"], "starter": x["starter"]}


def comment(sp, o):
    H, A, p = o["home_ko"], o["away_ko"], o["p"]
    fav, dog, q, sg = (H, A, p, 1) if p >= 0.5 else (A, H, 1 - p, -1)
    s = [f"{sp.ko}, {H} 대 {A}."]
    s.append(f"승리 확률 {H} {p:.0%}, {A} {1-p:.0%}로 " + ("박빙입니다." if q < 0.54 else
             f"{josa(fav, '이가')} {'확실한 우세' if q >= 0.7 else '우세' if q >= 0.6 else '근소한 우세'}입니다."))
    s.append(f"최근 5경기 {josa(H, '은는')} {o['form'][0]}, {josa(A, '은는')} {o['form'][1]}입니다.")
    pro = next((g for g, c in o["drivers"] if c * sg > 0.15 * (0.2 if sp.count else 1) and o["lead"][g] * sg > 0), None)
    if pro:
        s.append(f"{GROUP_KO[pro]}에서 {josa(fav, '이가')} 앞서는 점이 가장 큰 근거입니다.")
    elif sg > 0:
        s.append(f"{josa(H, '은는')} 전력 우위보다 홈 이점에 기댑니다.")
    if o["starters"] and all(o["starters"]):
        s.append(f"선발 {sp.starter}는 {H} {o['starters'][0]}, {A} {o['starters'][1]}입니다.")
    tired = [t for t, b in zip((H, A), o["b2b"]) if b]
    if tired and sp.path and sp.length != 9:
        s.append(f"{josa(', '.join(tired), '은는')} 이틀 연속 경기입니다.")
    n = [sum(j["status"].lower().startswith(("out", "injured", "suspen")) for j in x) for x in o["inj"]]
    if any(n):
        s.append(f"결장 명단에 {H} {n[0]}명, {A} {n[1]}명이 올라 있습니다.")
    s.append(f"예상 스코어는 {o['score'][0]} 대 {o['score'][1]}입니다.")
    return " ".join(s)


OUT = espn.ROOT / "data"
LOG, METRICS = OUT / "predictions_games.jsonl", OUT / "metrics_games.json"


def now():
    return pd.Timestamp.now("UTC")


POOL = {"vleague_m": "vleague_w", "vleague_w": "vleague_m"}  # 두 시즌뿐이라 팀 평점은 따로, 계수는 남녀 경기를 합쳐 학습


def train(code):
    """학습 결과를 저장하고 검증 성적을 돌려준다."""
    sp = espn.all_sports()[code]
    res, _ = espn.load(code)
    if len(res) < (120 if code in POOL else 200):
        raise ValueError(f"{code}: 끝난 경기가 {len(res)}개뿐이라 학습하기에 부족합니다.")
    f, st = build(res, sp)
    if code in POOL:
        g, _ = build(espn.load(POOL[code])[0], sp)
        f = pd.concat([f.assign(code=code), g.assign(code=POOL[code])]).sort_values(["start", "id"]).reset_index(drop=True)
    mdl = Model().fit(f)
    (espn.RAW / f"bundle_{code}.pkl").write_bytes(pickle.dumps((mdl, st)))
    return {"through": res.start.max().isoformat(), "backtest": backtest(f, own=code if code in POOL else None)}


def upcoming(code, days):
    p = espn.RAW / f"bundle_{code}.pkl"
    if not p.exists():
        raise SystemExit("먼저 daily 또는 games-train을 실행하세요.")
    mdl, st = pickle.loads(p.read_bytes())  # 이 프로그램이 직접 만든 파일만 읽는다
    todo = espn.load(code)[1]
    todo = todo[(todo.start > now()) & (todo.start < now() + pd.Timedelta(days=days))]
    return mdl, predict(code, espn.all_sports()[code], mdl, st, todo.reset_index(drop=True), espn.injuries(code))


def read_log():
    return {(o["sport"], o["id"]): o for o in map(json.loads, LOG.read_text(encoding="utf-8").splitlines())} if LOG.exists() else {}


def save(preds):
    """아직 시작하지 않은 경기만 기록하거나 고친다. 시작한 경기의 예측은 바뀌지 않는다."""
    log, t = read_log(), now()
    for o in preds:
        if pd.Timestamp(o["start"]) > t:
            log[(o["sport"], o["id"])] = {k: o[k] for k in ("sport", "id", "start", "home", "away", "p", "score", "h", "a")} | {"made_at": t.isoformat(timespec="seconds")}
    LOG.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in log.values()), encoding="utf-8")


def review(code):
    act = {m.id: m for m in espn.load(code)[0].itertuples(index=False)}
    rows = []
    for (s, i), o in read_log().items():
        m = act.get(i)
        if s != code or m is None or m.hs == m.as_ or pd.Timestamp(o["made_at"]) >= m.start:
            continue
        q = o["p"] if m.hs > m.as_ else 1 - o["p"]
        rows.append({**o, "actual": [int(m.hs), int(m.as_)], "hit": q > 0.5, "loss": -math.log(q), "err": abs(o["h"] - o["a"] - m.hs + m.as_)})
    if not rows:
        return None
    p = np.array([r["p"] for r in rows])
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    var = p * np.log(p) ** 2 + (1 - p) * np.log(1 - p) ** 2 - ent ** 2
    loss = np.array([r["loss"] for r in rows])
    return {"rows": sorted(rows, key=lambda r: r["start"], reverse=True), "n": len(rows), "acc": float(np.mean([r["hit"] for r in rows])),
            "expected_acc": float(np.maximum(p, 1 - p).mean()), "err": float(np.mean([r["err"] for r in rows])),
            "z": float((loss.sum() - ent.sum()) / max(math.sqrt(var.sum()), 1e-9))}
