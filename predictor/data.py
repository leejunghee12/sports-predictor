"""데이터 수집. 우선순위: football-data.co.uk(최신) > GitHub 통합 CSV > openfootball."""
import datetime as dt
import json
import pathlib
import urllib.request

import pandas as pd

from .teams import ALIAS

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
LEAGUES = {"E0": "프리미어리그", "SP1": "라리가", "D1": "분데스리가", "I1": "세리에 A", "F1": "리그 1"}
TIER2 = {"E1": "E0", "SP2": "SP1", "D2": "D1", "I2": "I1", "F2": "F1"}
OPENFB = {"E0": "en.1", "SP1": "es.1", "D1": "de.1", "I1": "it.1", "F1": "fr.1"}
BASE = "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv"
COLS = {"Division": "div", "MatchDate": "date", "HomeTeam": "home", "AwayTeam": "away",
        "FTHome": "hg", "FTAway": "ag", "HTHome": "hthg", "HTAway": "htag",
        "HomeShots": "hs", "AwayShots": "as_", "HomeTarget": "hst", "AwayTarget": "ast",
        "OddHome": "oh", "OddDraw": "od", "OddAway": "oa"}
FD = {"Div": "div", "Date": "date", "HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag",
      "HTHG": "hthg", "HTAG": "htag", "HS": "hs", "AS": "as_", "HST": "hst", "AST": "ast",
      "B365H": "oh", "B365D": "od", "B365A": "oa"}


def season_of(d):
    return d.year if d.month >= 7 else d.year - 1


def season_series(dates):
    """시즌 시작 연도. 2019/20은 코로나로 8월까지 이어졌으므로 별도 처리."""
    s = dates.dt.year - (dates.dt.month < 7).astype(int)
    return s.mask((dates >= "2020-07-01") & (dates < "2020-08-15"), 2019)


def _get(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        body = r.read()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(body)
    tmp.replace(path)


def fetch(today=None):
    """내려받기. 실패한 소스는 건너뛰되 목록으로 알려 준다(기존 파일은 유지)."""
    RAW.mkdir(parents=True, exist_ok=True)
    y = season_of(today or dt.date.today())
    jobs = [(BASE, "matches.csv")]
    for div, code in OPENFB.items():
        jobs.append((f"https://raw.githubusercontent.com/openfootball/football.json/master/{y}-{(y+1)%100:02d}/{code}.json",
                     f"fixtures_{y}_{div}.json"))
    for s in (y - 1, y):
        for div in [*LEAGUES, *TIER2]:
            jobs.append((f"https://football-data.co.uk/mmz4281/{s%100:02d}{(s+1)%100:02d}/{div}.csv", f"fd_{s}_{div}.csv"))
    failed = []
    for url, name in jobs:
        try:
            _get(url, RAW / name)
        except OSError as e:
            failed.append((name, str(e)))
    return failed


def _ft(score):
    if isinstance(score, dict):
        return score.get("ft")
    return score or None


def load():
    """(경기 결과 DataFrame, 예정 경기 DataFrame)"""
    base = pd.read_csv(RAW / "matches.csv", usecols=list(COLS), low_memory=False).rename(columns=COLS)
    base = base[base["div"].isin([*LEAGUES, *TIER2])].assign(src=1)
    base["date"] = pd.to_datetime(base["date"])
    parts = [base]
    for p in sorted(RAW.glob("fd_*.csv")):
        d = pd.read_csv(p, encoding="utf-8-sig", encoding_errors="replace")
        d = d[[c for c in FD if c in d]].rename(columns=FD).dropna(subset=["home", "away", "hg"])
        d["date"] = pd.to_datetime(d["date"], dayfirst=True)
        parts.append(d.assign(src=0))
    fx = []
    for p in sorted(RAW.glob("fixtures_*.json")):
        div = p.stem.split("_")[2]
        for m in json.loads(p.read_text(encoding="utf-8"))["matches"]:
            unknown = {m["team1"], m["team2"]} - set(ALIAS)
            if unknown:
                raise ValueError(f"teams.py에 없는 팀: {unknown}")
            ft = _ft(m.get("score"))
            fx.append({"div": div, "date": pd.Timestamp(m["date"]), "time": m.get("time", ""),
                       "home": ALIAS[m["team1"]], "away": ALIAS[m["team2"]],
                       "hg": ft[0] if ft else None, "ag": ft[1] if ft else None})
    fx = pd.DataFrame(fx, columns=["div", "date", "time", "home", "away", "hg", "ag"])
    fx["season"] = season_series(fx["date"])
    parts.append(fx.dropna(subset=["hg"]).drop(columns=["time", "season"]).assign(src=2))
    res = pd.concat([p for p in parts if len(p)], ignore_index=True).dropna(subset=["hg", "ag"])
    res["season"] = season_series(res["date"])
    key = ["season", "div", "home", "away"]
    # 한 시즌 같은 홈·원정 조합은 한 번뿐이므로 소스가 겹치면 정보가 많은 쪽만 남긴다.
    res = res.sort_values("src").drop_duplicates(key).sort_values(["date", "div", "home"]).reset_index(drop=True)
    num = ["hg", "ag", "hthg", "htag", "hs", "as_", "hst", "ast", "oh", "od", "oa"]
    res[num] = res[num].apply(pd.to_numeric, errors="coerce")
    done = set(map(tuple, res[key].values))
    todo = fx[[tuple(k) not in done for k in fx[key].values]].drop(columns=["hg", "ag"])
    return res.drop(columns="src"), todo.sort_values(["date", "time", "home"]).reset_index(drop=True)
