"""국내 리그 수집. KBL과 K리그 공식 사이트가 화면에 쓰는 비공식 주소를 천천히 부른다.

KBO(koreabaseball.com)와 KOVO(kovo.co.kr)는 robots.txt로 자동 수집을 금지하므로 넣지 않는다.
허가를 받았거나 계약한 자료가 있으면 data/custom/에 CSV로 넣는다.
"""
import datetime as dt
import json
import time
import urllib.request

import pandas as pd

from .data import RAW

PAUSE = 1.0
KBL_ALIAS = {"65": "64", "30": "66", "73": "66"}  # 전자랜드->한국가스공사, 오리온->캐롯->소노(선수단 승계)
KBL_TYPES = {"01": 0, "03": 1, "04": 1}  # 정규, 플레이오프, 챔피언결정전. 컵·EASL·올스타 제외


def _call(url, headers, body=None):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json", **headers},
                                 data=json.dumps(body).encode() if body is not None else None)
    for wait in (5, 20, None):
        time.sleep(PAUSE)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except OSError as e:
            if wait is None or getattr(e, "code", 500) < 500 and e.code != 429:
                raise
            time.sleep(wait)


def _write(d, path):
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    d.to_csv(tmp, index=False)
    tmp.replace(path)


def parse_kbl(rows, today):
    out, names = [], {}
    for x in sorted(rows, key=lambda x: x["gameDate"]):
        if x["seasonGrade"] != 1 or x["gameCode"] not in KBL_TYPES:
            continue
        h, a = (KBL_ALIAS.get(x[k], x[k]) for k in ("tcodeH", "tcodeA"))
        for c, n in ((h, x["tnameH"]), (a, x["tnameA"])):
            if n:
                names[c] = n
        t = pd.Timestamp(f"{x['gameDate']} {(x.get('gameStart') or '1900').zfill(4)}", tz="Asia/Seoul").tz_convert("UTC")
        done = int(str(x["isEnded"]) == "1" or bool(x["scoreH"]) and x["gameDate"] < today.strftime("%Y%m%d"))
        out.append({"id": x["gmkey"], "start": t.strftime("%Y-%m-%dT%H:%MZ"), "season": int(x["seasonName1"][:4]) + 1,
                    "post": KBL_TYPES[x["gameCode"]], "neutral": 0, "done": done, "home": h, "hs": x["scoreH"] if done else None, "hid": h, "hp": "",
                    "away": a, "as": x["scoreA"] if done else None, "aid": a, "ap": ""})
    for r in out:
        r["home"], r["away"] = names.get(r["hid"], r["hid"]), names.get(r["aid"], r["aid"])
    return out


def fetch_kbl(today=None):
    today = today or dt.date.today()
    path, cur = RAW / "games_kbl.csv", today.year if today.month >= 8 else today.year - 1
    first = cur if path.exists() else 2005
    rows = []
    for y in range(first, cur + 1):
        r = _call(f"https://api.kbl.or.kr/match/list?fromDate={y}0901&toDate={y+1}0831", {"Channel": "WEB", "TeamCode": "XX"})
        if not isinstance(r, list):
            raise ValueError(f"KBL 응답 형식이 바뀌었습니다: {str(r)[:100]}")
        rows += r
    new = pd.DataFrame(parse_kbl(rows, today))
    if path.exists():
        old = pd.read_csv(path, dtype={"id": str, "hid": str, "aid": str}, keep_default_na=False)
        new = pd.concat([old[old.season <= cur], new])
    _write(new.sort_values(["start", "id"]), path)


def fetch_kleague(today=None):
    """K리그1·2. 월 단위로만 응답하므로 첫 수집은 5분 이상 걸린다."""
    today = today or dt.date.today()
    path = RAW / "games_kleague.csv"
    old = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else None
    now = today.year * 12 + today.month - 1
    # 처음: 2013년부터(그 전은 비어 있다) 전부. 이후: 지난달부터 올해 말(12월이면 다음 해 봄)까지의 일정
    ms = [m for m in range(2013 * 12 if old is None else now - 1, max(today.year * 12 + 12, now + 5)) if 1 <= m % 12 <= 11]
    part, rows = path.with_suffix(".part.json"), []
    if old is None and part.exists():  # 첫 수집이 끊겼으면 이어받는다
        saved = json.loads(part.read_text(encoding="utf-8"))
        rows, ms = saved["rows"], [m for m in ms if m > saved["month"]]
    for m in ms:
        y, mo = m // 12, m % 12 + 1
        for lg in ("1", "2"):
            got = _call("https://www.kleague.com/getScheduleList.do", {"Content-Type": "application/json"},
                        {"leagueId": lg, "year": str(y), "month": f"{mo:02d}"})["data"].get("scheduleList") or []
            rows += [{"id": f"{y}-{lg}-{g['meetSeq']}-{g['gameId']}", "div": f"K{lg}", "season": y, "date": g["gameDate"].replace(".", "-"),
                      "time": g["gameTime"] or "", "home": g["homeTeam"], "away": g["awayTeam"], "home_n": g["homeTeamName"], "away_n": g["awayTeamName"],
                      "hg": g["homeGoal"] if g["endYn"] == "Y" else "", "ag": g["awayGoal"] if g["endYn"] == "Y" else ""} for g in got]
        if old is None:
            RAW.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps({"month": m, "rows": rows}), encoding="utf-8")
    new = pd.DataFrame(rows)
    if old is not None:
        done = {f"{m // 12}-{m % 12 + 1:02d}" for m in ms}
        new = pd.concat([old[~old.date.str[:7].isin(done)], new])
    _write(new.astype(str).drop_duplicates("id").sort_values(["date", "id"]), path)
    part.unlink(missing_ok=True)


def load_kleague():
    """축구 엔진이 쓰는 형식의 (끝난 경기, 예정 경기)."""
    d = pd.read_csv(RAW / "games_kleague.csv", dtype={"home": str, "away": str}, keep_default_na=False, na_values={"hg": [""], "ag": [""]})
    d["date"] = pd.to_datetime(d["date"])
    names = {**dict(zip(d.away, d.away_n)), **dict(zip(d.home, d.home_n))}
    d["home"], d["away"] = d.home.map(names), d.away.map(names)
    for c in ("hthg", "htag", "hs", "as_", "hst", "ast", "oh", "od", "oa"):
        d[c] = float("nan")
    d = d.drop(columns=["home_n", "away_n"]).sort_values(["date", "time", "id"])
    done = d.hg.notna() & d.ag.notna()
    todo = d[~done & (d["div"] == "K1") & (d.date > d.date[done].max() - pd.Timedelta(days=3))]
    return d[done].reset_index(drop=True), todo.drop(columns=["hg", "ag"]).reset_index(drop=True)
