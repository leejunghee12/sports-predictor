"""경기 전 시점 정보만으로 특징을 만든다. 각 경기는 '읽고 -> 갱신' 순서라 결과가 새지 않는다."""
import collections
import math

import numpy as np
import pandas as pd

from .data import TIER2 as _TIER2

TIER2 = {**_TIER2, "K2": "K1"}

GROUPS = {
    "elo": ["elo_diff"],
    "rating": ["xg_lh", "xg_la", "g_lh", "g_la"],
    "form": ["f5", "f10", "f20"],
    "venue": ["home_res", "away_res"],
    "h2h": ["h2h"],
    "schedule": ["rest_diff", "rest_h", "rest_a", "load_diff"],
    "change": ["prom_h", "prom_a", "early"],
}
GROUP_KO = {"elo": "팀 전력(Elo)", "rating": "공격·수비 효율", "form": "최근 경기력", "venue": "홈·원정 성향",
            "h2h": "상대 전적", "schedule": "체력·일정", "change": "승격·시즌 초반"}
FEATURES = [f for g in GROUPS.values() for f in g]
ELO_HOME, ELO_K = 60.0, 18.0


class Team:
    def __init__(self, div):
        t2 = div in TIER2
        self.div, self.elo = div, 1350.0 if t2 else 1500.0
        self.r = {"g": [0.0, 0.0], "xg": [0.0, 0.0]}  # 로그 척도 [공격, 실점 성향]
        self.res = collections.deque(maxlen=20)   # 기대 대비 승점 잔차(상대 수준 보정)
        self.vres = {"h": 0.0, "a": 0.0}
        self.dates = collections.deque(maxlen=10)
        self.log = collections.deque(maxlen=5)
        self.season, self.n, self.prom = None, 0, 0


class State:
    def __init__(self, xg=(0.29, 0.03)):
        self.t, self.h2h, self.xg = {}, {}, xg
        self.lg = {}  # 리그별 평균 [홈 득점, 원정 득점], 느린 이동평균

    def team(self, name, div, season):
        # 국가를 키에 넣어 동명 팀 충돌을 막는다.
        key = (TIER2.get(div, div), name)
        t = self.t.get(key)
        if t is None:
            t = self.t[key] = Team(div)
        if t.season != season:
            if t.season is not None:
                for r in t.r.values():
                    r[0] *= 0.85
                    r[1] *= 0.85
                t.elo += 0.1 * ((1350 if div in TIER2 else 1500) - t.elo)
                t.vres = {k: v * 0.7 for k, v in t.vres.items()}
            t.prom = 0
            if t.div != div:
                s = -0.22 if t.div in TIER2 else 0.22  # 승격이면 공격↓ 실점↑
                for r in t.r.values():
                    r[0] += s
                    r[1] -= s
                t.prom = int(t.div in TIER2)
                t.div = div
            t.season, t.n = season, 0
        return t

    def _lam(self, h, a, div, k):
        mh, ma = self.lg.setdefault(div, [1.5, 1.15])
        return mh * math.exp(h.r[k][0] + a.r[k][1]), ma * math.exp(a.r[k][0] + h.r[k][1])

    def features(self, div, date, season, home, away):
        h, a = self.team(home, div, season), self.team(away, div, season)
        m = lambda t, n: float(np.mean(list(t.res)[-n:])) if t.res else 0.0
        rest = lambda t: min((date - t.dates[-1]).days, 14) if t.dates else 14
        load = lambda t: sum((date - d).days <= 21 for d in t.dates)
        gl, xl = self._lam(h, a, div, "g"), self._lam(h, a, div, "xg")
        hh = self.h2h.get((TIER2.get(div, div), *sorted((home, away))), ())
        # 맞대결 잔차: 최근 5번, 표본이 적으면 0으로 수축. 부호는 이름순 첫 팀 기준.
        sg = 1 if home < away else -1
        return {
            "elo_diff": (h.elo - a.elo) / 100, "xg_lh": math.log(xl[0]), "xg_la": math.log(xl[1]),
            "g_lh": math.log(gl[0]), "g_la": math.log(gl[1]),
            "f5": m(h, 5) - m(a, 5), "f10": m(h, 10) - m(a, 10), "f20": m(h, 20) - m(a, 20),
            "home_res": h.vres["h"], "away_res": a.vres["a"], "h2h": sg * sum(hh) / (len(hh) + 5),
            "rest_h": rest(h), "rest_a": rest(a), "rest_diff": rest(h) - rest(a), "load_diff": load(h) - load(a),
            "prom_h": h.prom, "prom_a": a.prom, "early": int(min(h.n, a.n) < 5),
        }

    def update(self, m):
        h, a = self.team(m.home, m.div, m.season), self.team(m.away, m.div, m.season)
        eh = 1 / (1 + 10 ** (-(h.elo + ELO_HOME - a.elo) / 400))
        s = 1.0 if m.hg > m.ag else 0.5 if m.hg == m.ag else 0.0
        d = ELO_K * math.log1p(abs(m.hg - m.ag) + (m.hg == m.ag) * 0.7) / math.log(2) * (s - eh)
        h.elo += d
        a.elo -= d
        xl = self._lam(h, a, m.div, "xg")
        if m.hst == m.hst and m.hs == m.hs and m.ast == m.ast and m.as_ == m.as_:
            c1, c2 = self.xg
            xh, xa = c1 * m.hst + c2 * (m.hs - m.hst), c1 * m.ast + c2 * (m.as_ - m.ast)
        else:  # 슈팅 기록이 없으면 골과 기대치의 중간값
            xh, xa = (m.hg + xl[0]) / 2, (m.ag + xl[1]) / 2
        for k, oh, oa, lr in (("g", m.hg, m.ag, 0.035), ("xg", xh, xa, 0.06)):
            lh, la = self._lam(h, a, m.div, k)
            for t, i, e in ((h, 0, oh - lh), (a, 1, oh - lh), (a, 0, oa - la), (h, 1, oa - la)):
                t.r[k][i] += lr * max(-3, min(3, e))
        lg = self.lg[m.div]
        lg[0] += 0.003 * (m.hg - lg[0])
        lg[1] += 0.003 * (m.ag - lg[1])
        h.res.append(s - eh)
        a.res.append(eh - s)
        h.vres["h"] += 0.1 * (s - eh - h.vres["h"])
        a.vres["a"] += 0.1 * (eh - s - a.vres["a"])
        key = (TIER2.get(m.div, m.div), *sorted((m.home, m.away)))
        sg = 1 if m.home < m.away else -1
        self.h2h.setdefault(key, collections.deque(maxlen=5)).append(sg * (s - eh))
        for t, gf, ga, opp, ha in ((h, m.hg, m.ag, m.away, "H"), (a, m.ag, m.hg, m.home, "A")):
            t.dates.append(m.date)
            t.log.append((int(gf), int(ga), opp, ha))
            t.n += 1


def xg_weights(res, before=2010):
    """유효슛·빗나간 슛의 골 환산 계수. 평가 구간과 겹치지 않는 2010년 이전 자료로만 추정."""
    d = res[(res.season < before)].dropna(subset=["hs", "hst", "as_", "ast"])
    if d.empty:  # 슈팅 기록이 없는 리그. 갱신 때도 골로 대신하므로 이 값은 쓰이지 않는다
        return 0.21, 0.017
    x = np.r_[np.c_[d.hst, d.hs - d.hst], np.c_[d.ast, d.as_ - d.ast]]
    c = np.linalg.lstsq(x, np.r_[d.hg, d.ag], rcond=None)[0]
    return float(c[0]), float(c[1])


def build(res):
    """전 경기 특징표와 마지막 시점 상태."""
    st, rows = State(xg_weights(res)), []
    for m in res.itertuples(index=False):
        rows.append(st.features(m.div, m.date, m.season, m.home, m.away))
        st.update(m)
    return pd.concat([res.reset_index(drop=True), pd.DataFrame(rows)], axis=1), st
