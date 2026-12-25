"""통계 모델(포아송+Dixon-Coles) + 로지스틱 + 그래디언트 부스팅을 로그 가중 결합."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

N = 11  # 0~10골
I, J = np.indices((N, N))
REGION = np.where(I > J, 0, np.where(I == J, 1, 2))  # 0 홈승 1 무 2 원정승


def matrices(lh, la, rho):
    """(경기 수, 11, 11) 스코어 확률표. rho는 저득점 무승부 보정."""
    lh, la = np.atleast_1d(lh).astype(float), np.atleast_1d(la).astype(float)
    g = np.arange(N)
    m = poisson.pmf(g, lh[:, None])[:, :, None] * poisson.pmf(g, la[:, None])[:, None, :]
    m[:, 0, 0] *= 1 - lh * la * rho
    m[:, 0, 1] *= 1 + lh * rho
    m[:, 1, 0] *= 1 + la * rho
    m[:, 1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum((1, 2), keepdims=True)


def wdl(m):
    return np.stack([m[:, REGION == k].sum(1) for k in range(3)], 1)


def outcome(d):
    return np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))


def logloss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def pool(ps, w):
    z = sum(wi * np.log(np.clip(p, 1e-9, 1)) for wi, p in zip(w, ps))
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


class Model:
    def _fit_base(self, d):
        x, y = d[FEATURES], outcome(d)
        self.gh = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=500)).fit(x, d.hg)
        self.ga = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=500)).fit(x, d.ag)
        self.lr = make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=1000)).fit(x, y)
        self.gb = HistGradientBoostingClassifier(learning_rate=0.03, max_iter=130, max_leaf_nodes=8,
                                                 min_samples_leaf=150, l2_regularization=5, random_state=0).fit(x, y)
        lh, la = self.gh.predict(x), self.ga.predict(x)
        hg, ag = (np.minimum(d[c].to_numpy(int), N - 1) for c in ("hg", "ag"))
        ix = np.arange(len(d))
        nll = lambda r: -np.log(np.clip(matrices(lh, la, r)[ix, hg, ag], 1e-12, 1)).mean()
        self.rho = float(minimize_scalar(nll, bounds=(-0.2, 0.1), method="bounded", options={"xatol": 1e-3}).x)

    def _base(self, x):
        lh, la = self.gh.predict(x), self.ga.predict(x)
        return lh, la, [wdl(matrices(lh, la, self.rho)), self.lr.predict_proba(x), self.gb.predict_proba(x)]

    def fit(self, d):
        """마지막 2시즌으로 결합 가중치를 정한 뒤 전체 자료로 다시 학습."""
        cut = d.season.max() - 1
        va = d[d.season >= cut]
        self._fit_base(d[d.season < cut])
        ps, y = self._base(va[FEATURES])[2], outcome(va)
        r = minimize(lambda w: logloss(pool(ps, w), y) + 1e-3 * np.sum((w - 1 / 3) ** 2),
                     np.ones(3) / 3, bounds=[(0, 1.5)] * 3)
        self.w = r.x
        self._fit_base(d)
        return self

    def predict(self, x):
        """(홈 기대득점, 원정 기대득점, 승무패 확률, 승무패에 맞춘 스코어표)"""
        x = x[FEATURES]
        lh, la, ps = self._base(x)
        p = pool(ps, self.w)
        m = matrices(lh, la, self.rho)
        return lh, la, p, m * (p / wdl(m))[:, REGION]

    def contributions(self, x):
        """포아송 모델 기준, 평균 경기 대비 각 특징이 log(홈득점/원정득점)에 더한 값."""
        x = x[FEATURES]
        return (self.gh[0].transform(x) * self.gh[1].coef_ - self.ga[0].transform(x) * self.ga[1].coef_)
