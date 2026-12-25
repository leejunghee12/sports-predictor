import numpy as np
import pandas as pd
import pytest

from predictor import data, features
from predictor.adjust import live, simulate
from predictor.model import matrices, pool, wdl
from predictor.teams import josa, resolve


def toy(n=60):
    rng = np.random.default_rng(1)
    t = ["A", "B", "C", "D"]
    rows = []
    for i in range(n):
        h, a = rng.choice(t, 2, replace=False)
        rows.append(dict(div="E0", date=pd.Timestamp("2008-08-01") + pd.Timedelta(days=4 * i), home=h, away=a,
                         hg=float(rng.poisson(1.5)), ag=float(rng.poisson(1.1)), hs=12., as_=9., hst=5., ast=3.))
    d = pd.DataFrame(rows)
    d["season"] = data.season_series(d.date)
    return d


def test_no_future_leak():
    d = toy()
    changed = d.copy()
    changed.loc[40:, ["hg", "ag", "hst"]] = 9.0
    w = features.xg_weights
    features.xg_weights = lambda r: (0.2, 0.02)
    try:
        a, b = features.build(d)[0], features.build(changed)[0]
    finally:
        features.xg_weights = w
    # 40번 경기 자신의 특징도 그 경기 결과에 영향받으면 안 된다
    pd.testing.assert_frame_equal(a.loc[:40, features.FEATURES], b.loc[:40, features.FEATURES])
    assert not a.loc[41:, features.FEATURES].equals(b.loc[41:, features.FEATURES])


def test_probabilities():
    m = matrices([1.6, 0.4], [1.1, 2.8], -0.05)
    assert np.allclose(m.sum((1, 2)), 1) and np.allclose(wdl(m).sum(1), 1)
    p = wdl(m)
    assert np.allclose(pool([p, p], [0.5, 0.5]), p)


def test_absence_moves_the_right_way():
    p = wdl(matrices(1.5, 1.2, -0.05))[0]
    base = simulate(1.5, 1.2, -0.05, p)
    assert np.allclose(base["p"], p)
    assert np.allclose(base["sim_p"], p, atol=0.02)
    ab = dict(side="home", player="x", role="FW", importance=1.0, replacement=0.0, p_out=1.0)
    full = simulate(1.5, 1.2, -0.05, p, {"absences": [ab]})
    half = simulate(1.5, 1.2, -0.05, p, {"absences": [{**ab, "p_out": 0.5}]})
    assert full["p"][0] < half["p"][0] < p[0]
    assert simulate(1.5, 1.2, -0.05, p, {"neutral": True})["p"][0] < p[0]
    with pytest.raises(ValueError):
        simulate(1.5, 1.2, 0, p, {"absences": [{**ab, "role": "골키퍼"}]})


def test_live():
    assert live(1.5, 1.2, 90, 1, 0)["p"] == pytest.approx([1, 0, 0])
    assert live(1.5, 1.2, 60, 1, 0, red_h=1)["p"][0] < live(1.5, 1.2, 60, 1, 0)["p"][0]
    assert live(1.5, 1.2, 44, 0, 0)["exp"][0] > live(1.5, 1.2, 46, 0, 0)["exp"][0]


def test_names_and_season():
    assert resolve("토트넘") == resolve("Tottenham Hotspur FC") == "Tottenham"
    assert josa("첼시", "은는") == "첼시는" and josa("아스널", "은는") == "아스널은"
    s = data.season_series(pd.Series(pd.to_datetime(["2020-07-26", "2020-09-12", "2026-12-25"])))
    assert list(s) == [2019, 2020, 2026]
