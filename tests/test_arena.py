import json

import numpy as np
import pandas as pd
import pytest

from predictor import arena, espn
from predictor.names import ko, resolve


def toy(n=900, sets=0):
    rng = np.random.default_rng(3)
    t = {"A": 6, "B": 2, "C": -2, "D": -6}
    rows = []
    for i in range(n):
        h, a = rng.choice(list(t), 2, replace=False)
        x, y = round(rng.normal(82 + t[h], 9)), round(rng.normal(78 + t[a], 9))
        rows.append(dict(date=str((pd.Timestamp("2021-10-01") + pd.Timedelta(days=i * 2)).date()), season=2022 + i // 180,
                         home=h, away=a, hs=x + (x == y), **{"as": y}))
    return pd.DataFrame(rows)


@pytest.fixture
def custom(tmp_path, monkeypatch):
    monkeypatch.setattr(espn, "CUSTOM", tmp_path)
    monkeypatch.setattr(espn, "RAW", tmp_path)
    monkeypatch.setattr(arena, "LOG", tmp_path / "log.jsonl")
    (tmp_path / "testlg.json").write_text(json.dumps(dict(name="KBL", count=False, length=40, unit="분", point="점")))
    d = toy()
    soon = (pd.Timestamp.now("Asia/Seoul") + pd.Timedelta(days=2)).date()
    d.loc[len(d)] = [str(soon), 2027, "A", "D", None, None]
    d.to_csv(tmp_path / "testlg.csv", index=False)
    return tmp_path


def test_custom_league_end_to_end(custom):
    b = arena.train("testlg")["backtest"]
    assert b["model"]["acc"] > b["baseline"]["acc"]
    ps = arena.upcoming("testlg", 5)[1]
    assert len(ps) == 1 and ps[0]["p"] > 0.7 and ps[0]["score"][0] > ps[0]["score"][1]
    arena.save(ps)
    late = {**ps[0], "id": "x", "start": "2020-01-01T00:00:00+00:00"}  # 이미 시작한 경기는 기록하지 않는다
    arena.save([late])
    assert len(arena.read_log()) == 1 and arena.review("testlg") is None


def test_no_future_leak(custom):
    sp = espn.all_sports()["testlg"]
    a, _ = espn.load("testlg")
    b = a.copy()
    b.loc[500:, "hs"] += 30
    x, y = arena.build(a, sp)[0], arena.build(b, sp)[0]
    c = arena.FEATURES + arena.TOTAL
    pd.testing.assert_frame_equal(x.loc[:500, c], y.loc[:500, c])
    assert not x.loc[501:, c].equals(y.loc[501:, c])


def test_sets():
    assert arena.series(0.5, 0, 0, 3) == pytest.approx(0.5)
    assert arena.series(arena.set_prob(0.8, 3), 0, 0, 3) == pytest.approx(0.8)
    v = espn.Sport("배구", "", 0, (), 10, (0.02, 0.07), False, 5, "세트", "세트", sets=3)
    assert arena.live(v, {"p": 0.6}, 0, 3, 1, 1, 1) == 1 and arena.live(v, {"p": 0.6}, 0, 0, 2, 1, 1) < 0.3
    assert arena.score(v, 0.9, 0, 0, 1) == [3, 0] and arena.score(v, 0.45, 0, 0, 1)[1] == 3


def test_live_limits():
    n, m = espn.SPORTS["nba"], espn.SPORTS["mlb"]
    o = {"p": 0.6, "h": 112.0, "a": 109.0}
    assert arena.live(n, o, 48, 100, 99, 12, 1) == 1 and arena.live(n, o, 0, 0, 0, 12, 1) == pytest.approx(0.6, abs=0.01)
    r = {"p": 0.6, "h": 5.0, "a": 4.0}
    assert arena.live(m, r, 8, 3, 1, 4, 2.0) > arena.live(m, r, 5, 3, 1, 4, 2.0) > 0.6


def test_names():
    assert ko("New York Knicks") == "뉴욕 닉스" and ko("Indianapolis Colts") == "인디애나폴리스 콜츠"
    assert resolve("닉스", ["New York Knicks", "Brooklyn Nets"]) == "New York Knicks"
    with pytest.raises(ValueError):
        resolve("LA", ["Los Angeles Lakers", "LA Clippers"])
