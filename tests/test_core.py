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


def test_review_keeps_replay_and_live_apart(monkeypatch):
    from predictor import cli
    res = pd.DataFrame([dict(div="E0", date=pd.Timestamp("2026-12-26"), season=2026, home=h, away="X", hg=1., ag=0.) for h in "AB"])
    base = dict(season=2026, date="2026-12-26", away="X", p=[0.5, 0.3, 0.2], score=[1, 0], lh=1.4, la=1.0)
    log = [{**base, "home": "A", "through": "2026-12-21", "replay": True},
           {**base, "home": "B", "through": "2026-12-21", "replay": False},
           {**base, "home": "B", "through": "2026-12-26", "replay": False, "p": [1.0, 0.0, 0.0]}]  # 경기 후 예측은 제외
    monkeypatch.setattr(cli.data, "load", lambda: (res, None))
    monkeypatch.setattr(cli, "read_log", lambda k: log)
    r = cli.review()
    assert r["n"] == 1 and r["rows"][0]["home"] == "B" and r["rows"][0]["p"][0] == 0.5


def test_daily_refuses_older_data(monkeypatch, tmp_path):
    from predictor import cli
    m = tmp_path / "metrics.json"
    m.write_text('{"through": "2026-12-21"}')
    monkeypatch.setattr(cli.EURO, "metrics", m)
    monkeypatch.setattr(cli, "cmd_fetch", lambda _: None)
    monkeypatch.setattr(cli.data, "load", lambda: (pd.DataFrame({"date": [pd.Timestamp("2026-09-20")]}), None))
    with pytest.raises(SystemExit, match="중단"):
        cli.cmd_daily(None)


def test_korea_parsers(tmp_path, monkeypatch):
    import datetime as dt
    from predictor import korea
    g = lambda **k: {"seasonGrade": 1, "gameCode": "01", "gmkey": "a", "gameDate": "20261220", "gameStart": "1400", "isEnded": 1,
                     "tcodeH": "73", "tnameH": "고양 캐롯", "tcodeA": "55", "tnameA": "서울 SK", "scoreH": 80, "scoreA": 70,
                     "seasonName1": "2026-2027", **k}
    out = korea.parse_kbl([g(), g(gmkey="b", gameDate="20261230", isEnded=0, scoreH=0, scoreA=0, tcodeH="66", tnameH="고양 소노"),
                           g(gmkey="c", gameCode="10"), g(gmkey="d", seasonGrade=2)], dt.date(2026, 12, 25))
    assert [r["id"] for r in out] == ["a", "b"]  # 올스타·D리그 제외
    assert out[0]["home"] == out[1]["home"] == "고양 소노" and out[0]["season"] == 2027
    assert out[0]["start"] == "2026-12-20T05:00Z" and (out[0]["hs"], out[1]["hs"]) == (80, None)

    # K리그: 월별 갱신이 그 달만 바꾸고 이전 달은 보존한다
    monkeypatch.setattr(korea, "RAW", tmp_path)
    head = "id,div,season,date,time,home,away,home_n,away_n,hg,ag\n"
    (tmp_path / "games_kleague.csv").write_text(head + "2026-1-1-1,K1,2026,2026-03-01,14:00,K05,K26,전북,부천,2,3\n"
                                                "2026-1-1-9,K1,2026,2026-12-05,14:00,K05,K26,전북,부천,,\n", encoding="utf-8")
    k = {"meetSeq": 1, "gameId": 9, "gameDate": "2026.12.06", "gameTime": "14:00", "homeTeam": "K05", "awayTeam": "K26",
         "homeTeamName": "전북", "awayTeamName": "부천", "homeGoal": 1, "awayGoal": 1, "endYn": "Y"}
    monkeypatch.setattr(korea, "_call", lambda u, h, b: {"data": {"scheduleList": [k] if (b["leagueId"], b["year"], b["month"]) == ("1", "2026", "12") else []}})
    korea.fetch_kleague(dt.date(2026, 12, 25))
    res, todo = korea.load_kleague()
    assert list(res.date.dt.strftime("%Y-%m-%d")) == ["2026-03-01", "2026-12-06"] and todo.empty


def test_wkbl_and_vleague_parsers():
    import datetime as dt
    from predictor import korea
    li = lambda i, d, x, y: (f'<li class="game-item " data-id="{i}"><strong class="game-date">{d}(일)</strong><span class="game-time-place">16:00 청주</span>'
                             f'<dt><img src="http://x/teamlogo_01.png">\n KB스타즈 </dt><dd class="win">{x}</dd><dt><img src="http://x/teamlogo_07.png"> 신한은행</dt>\n<dd class=""> {y} </dd></li>')
    g = korea.parse_wkbl(li("04701049", "12.27", 77, 67) + li("04701060", "01.03", 0, 0))
    assert [(x["date"], x["season"], x["type"]) for x in g] == [("2026-12-27", 2027, "01"), ("2027-01-03", 2027, "01")]
    assert g[0]["teams"] == [["01", "KB스타즈", 77], ["07", "신한은행", 67]]

    e = lambda d, h, a, x=None, y=None: {"start": f"{d}T10:00:00", "home": h, "away": a, "hs": x, "as": y}
    r = korea.parse_vleague("vleague_w", [
        e("2026-12-05", "Daejeon KGC", "Hwaseong IBK Altos"), e("2026-12-05", "Daejeon Samsung Bluefangs", "Hwaseong IBK Altos", 0, 3),
        e("2026-12-06", "Daejeon KGC", "Hwaseong IBK Altos"), e("2027-01-03", "Daejeon KGC", "Hwaseong IBK Altos"),
        e("2027-01-03", "Daejeon Samsung Bluefangs", "Hwaseong IBK Altos")], dt.date(2026, 12, 31))
    assert [(x["home"], x["hs"], x["as"], x["done"]) for x in r] == [("대전 정관장", 0, 3, 1), ("대전 정관장", None, None, 0)]


def test_vleague_fix_and_gaps():
    import datetime as dt
    from predictor import korea
    day, H, A = dt.date(2026, 12, 5), "서울 우리카드", "부산 OK저축은행"
    ev = [{"start": "2026-12-05T10:00:00", "home": "Seoul Woori Card WooriWON", "away": "Ansan OK Financial Group Okman", "hs": None, "as": None}]
    gaps = set()
    assert korea.parse_vleague("vleague_m", ev, dt.date(2026, 12, 31), {}, gaps) == [] and gaps == {(day, H, A)}
    gaps = set()
    r = korea.parse_vleague("vleague_m", ev, dt.date(2026, 12, 31), korea.vleague_fix("vleague_m"), gaps)
    assert [(x["hs"], x["as"]) for x in r] == [(3, 2)] and not gaps


def test_blocks_seed_and_time_budget(tmp_path, monkeypatch):
    """시간이 다 되면 받은 것을 저장하고 멈추고, 다음 실행은 이어받는다. 저장된 기록이 없으면 seed에서 시작한다."""
    import pytest
    from predictor import korea
    seed, path, calls = tmp_path / "seed.csv", tmp_path / "x.csv", []
    seed.write_text('day,rows\nd1,[1]\n', encoding="utf-8")
    need = {"d1": False, "d2": False, "d3": False}
    clock = iter([0, 1, 9999])
    monkeypatch.setattr(korea.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError):
        korea._blocks(path, need, lambda d: calls.append(d) or [d], seed)
    monkeypatch.setattr(korea.time, "monotonic", lambda: 0)
    assert korea._blocks(path, need, lambda d: calls.append(d) or [d], seed) == [1, "d2", "d3"] and calls == ["d2", "d3"]


def test_comment_never_claims_a_false_lead():
    """계수가 뒤집혀도 최근 성적이 나쁜 팀을 앞선다고 말하지 않는다."""
    from predictor import arena, engine
    x = {"f5": .3, "f10": .2, "elo": 1, "slow": 1, "fast": 1, "home_res": 0, "away_res": 0, "h2h": 0, "rest": 0, "starter": 0}
    assert arena.lead(x, 1, 4)["form"] == 0 and arena.lead(x, 4, 1)["form"] == 1
    f = {"f5": .3, "f10": .2, "elo_diff": 1, "xg_lh": .1, "xg_la": 0, "g_lh": .1, "g_la": 0, "home_res": 0, "away_res": 0, "h2h": 0, "rest_diff": 0}
    win, loss = [(2, 0, "X", "H")] * 5, [(0, 2, "X", "H")] * 5
    assert engine.lead(f, loss, win, 0)["form"] == 0 and engine.lead(f, win, loss, 0)["form"] == 1
