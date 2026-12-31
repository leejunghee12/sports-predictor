"""국내 리그 수집. KBL, K리그, WKBL 데이터랩은 연맹 사이트가 화면에 쓰는 비공식 주소를 천천히 부른다.

V리그는 TheSportsDB 공개 API(무료 키, 분당 30회)에서 받는다. 이용자가 입력하는 자료라 빠진 경기가 있을 수 있다.
KBO(koreabaseball.com)와 KOVO(kovo.co.kr)는 robots.txt로 자동 수집을 금지하므로 부르지 않는다.
허가를 받았거나 계약한 자료가 있으면 data/custom/에 CSV로 넣는다.
"""
import datetime as dt
import gzip
import html
import http.client
import json
import re
import time
import urllib.request

import pandas as pd

from .data import RAW, ROOT

PAUSE = 1.0
KBL_ALIAS = {"65": "64", "30": "66", "73": "66"}  # 전자랜드->한국가스공사, 오리온->캐롯->소노(선수단 승계)
KBL_TYPES = {"01": 0, "03": 1, "04": 1}  # 정규, 플레이오프, 챔피언결정전. 컵·EASL·올스타 제외


def _call(url, headers, body=None, waits=(5, 20), pause=PAUSE, text=False):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json", "Accept-Encoding": "gzip", **headers},
                                 data=json.dumps(body).encode() if body is not None else None)
    for wait in (*waits, None):
        time.sleep(pause)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                b = r.read()
            b = gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
            return b.decode("utf-8") if text else json.loads(b)
        except (OSError, http.client.HTTPException) as e:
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


BUDGET = 480  # 한 리그를 한 번에 받는 시간(초). 넘으면 받은 데까지 저장하고 다음 실행에서 이어받는다


def _blocks(path, need, get, seed=None):
    """날짜 단위로 나눠 받는다. 받은 것은 바로 저장해 끊겨도 이어받고, need[날짜]가 참이면 이미 있어도 다시 받는다.
    seed는 저장된 기록이 없을 때 쓰는 저장소 안의 과거 기록이다."""
    end = time.monotonic() + BUDGET
    src = path if path.exists() else seed
    old = pd.read_csv(src, dtype=str, keep_default_na=False) if src else pd.DataFrame(columns=["day", "rows"])
    got = dict(zip(old.day, old.rows))
    todo = [d for d, again in need.items() if again or d not in got]
    try:
        for i, d in enumerate(todo):
            if time.monotonic() > end:
                raise TimeoutError(f"{path.name}: {len(todo)}개 중 {i}개까지 받고 시간 제한으로 멈췄습니다.")
            got[d] = json.dumps(get(d), ensure_ascii=False)
            if i % 20 == 19:
                _write(pd.DataFrame(sorted(got.items()), columns=["day", "rows"]), path)
    finally:
        _write(pd.DataFrame(sorted(got.items()), columns=["day", "rows"]), path)
    return [x for d in sorted(got) for x in json.loads(got[d])]


def _days(a, b, step=1):
    return [(a + dt.timedelta(i)).isoformat() for i in range(0, (b - a).days + 1, step)]


WKBL_ALIAS = {"08": "11", "10": "11"}  # KDB생명 -> OK저축은행 -> BNK 썸(선수단 승계)
WKBL_NAME = {"01": "청주 KB스타즈", "03": "용인 삼성생명", "05": "아산 우리은행", "07": "인천 신한은행", "09": "부천 하나은행", "11": "부산 BNK 썸"}
_ITEM = re.compile(r'<li class="game-item.*?data-id="(\d{8})".*?game-date">\s*(\d\d)\.(\d\d).*?game-time-place">\s*(\d\d:\d\d)?(.*?)</span>(.*?)</li>', re.S)
_TEAM = re.compile(r'teamlogo_(\w+)\.png">\s*(.*?)\s*</dt>\s*<dd[^>]*>\s*(\d*)\s*</dd>', re.S)


def parse_wkbl(page):
    out = []
    for i, mo, d, hm, place, rest in _ITEM.findall(page):
        t = _TEAM.findall(rest)
        if len(t) != 2:
            continue
        end = int(i[:3]) + 1980  # 038 -> 2017-18 시즌
        out.append({"id": i, "date": f"{end - (int(mo) >= 9)}-{mo}-{d}", "time": hm or "19:00", "season": end, "type": i[3:5], "place": html.unescape(place).strip(),
                    "teams": [[c, html.unescape(n), int(s or 0)] for c, n, s in t]})
    return out


def fetch_wkbl(today=None):
    today = today or dt.date.today()
    need = {}
    for y in range(2017, today.year + 1):
        for d in _days(dt.date(y, 10, 1), dt.date(y + 1, 4, 30), 7):
            if d <= (today + dt.timedelta(28)).isoformat():
                need[d] = d >= (today - dt.timedelta(21)).isoformat()
    rows = _blocks(RAW / "games_wkbl_weeks.csv", need, lambda d: parse_wkbl(_call(
        f"https://datalab.wkbl.or.kr/game/list/month?firstGameDate={d.replace('-', '')}&selectedId=&selectedGameDate=", {"Accept": "text/html"}, text=True)))
    out = {}
    for g in rows:
        (h, _, hs), (a, _, as_) = g["teams"]
        h, a = WKBL_ALIAS.get(h, h), WKBL_ALIAS.get(a, a)
        t = pd.Timestamp(f"{g['date']} {g['time']}", tz="Asia/Seoul").tz_convert("UTC")
        # 진행 중인 점수를 끝난 결과로 잘못 넣지 않도록 시작 뒤 3시간이 지나야 결과로 본다
        done = int(hs != as_ and t < pd.Timestamp.now("UTC") - pd.Timedelta(hours=3))
        if not done and g["date"] < today.isoformat():
            continue  # 취소된 경기
        out[g["id"]] = {"id": g["id"], "start": t.strftime("%Y-%m-%dT%H:%MZ"), "season": g["season"], "post": int(g["type"] != "01"), "neutral": 0, "done": done,
                        "home": WKBL_NAME.get(h, h), "hs": hs if done else None, "hid": h, "hp": "", "away": WKBL_NAME.get(a, a), "as": as_ if done else None, "aid": a, "ap": ""}
    _write(pd.DataFrame(out.values()).sort_values(["start", "id"]), RAW / "games_wkbl.csv")


# 페퍼저축은행 여자부는 2026-27 시즌부터 SOOP 수퍼스(선수단 인수), OK저축은행은 2025년 안산에서 부산으로 이전
VLEAGUE = {"vleague_m": "5757", "vleague_w": "5756"}
V_NAME = {"Incheon Korean Air Jumbos": "인천 대한항공", "Cheonan Hyundai Capital Skywalkers": "천안 현대캐피탈", "Daejeon Samsung Bluefangs": "대전 삼성화재",
          "Uijeongbu KB Insurance Stars": "의정부 KB손해보험", "Suwon KEPCO Vixtorm": "수원 한국전력", "Seoul Woori Card WooriWON": "서울 우리카드",
          "Ansan OK Financial Group Okman": "부산 OK저축은행", "Incheon Heungkuk Life Pink Spiders": "인천 흥국생명", "Suwon Hyundai E&C Hillstate": "수원 현대건설",
          "Daejeon KGC": "대전 정관장", "GS Caltex Seoul KIXX": "서울 GS칼텍스", "Gimcheon Korea Expressway Hi-pass": "김천 한국도로공사",
          "Hwaseong IBK Altos": "화성 IBK기업은행", "Gwangju Pepper Bank": "SOOP 수퍼스"}


VFIX = ROOT / "data" / "vleague_fix.csv"  # 출처에 점수가 빠진 경기를 보도 기사로 채운 표


def vleague_fix(code):
    d = pd.read_csv(VFIX)
    return {(dt.date.fromisoformat(r.date), r.home, r.away): (int(r.hs), int(r[6])) for r in d[d.league == code].itertuples(name="R")} if VFIX.exists() else {}


def parse_vleague(code, events, today, fix=None, gaps=None):
    """같은 날 같은 대진이 두 번 들어 있으면 점수가 있는 쪽을 쓴다. 지난 경기인데 점수가 없으면 보정표에서 찾고, 거기도 없으면 버린다."""
    out, fix = {}, fix or {}
    for e in events:
        h, a = e["home"], e["away"]
        if code == "vleague_w":  # 여자부 정관장이 남자부 삼성화재로 잘못 연결된 경기가 많다
            h, a = (x.replace("Daejeon Samsung Bluefangs", "Daejeon KGC") for x in (h, a))
        h, a = V_NAME.get(h, h), V_NAME.get(a, a)
        t = pd.Timestamp(e["start"], tz="UTC")
        day = t.tz_convert("Asia/Seoul").date()
        hs, as_ = (e["hs"], e["as"]) if e["hs"] is not None else fix.get((day, h, a), (None, None))
        done = int(max(hs or 0, as_ or 0) == 3 and min(hs or 0, as_ or 0) < 3)
        if gaps is not None:
            gaps.discard((day, h, a)) if done or out.get((day, h, a), {}).get("done") else gaps.add((day, h, a)) if day < today else None
        if not done and day < today or not done and out.get((day, h, a), {}).get("done"):
            continue
        out[day, h, a] = {"id": f"{code}-{day}-{h}", "start": t.strftime("%Y-%m-%dT%H:%MZ"), "season": day.year + (day.month >= 9), "post": 0, "neutral": 0, "done": done,
                          "home": h, "hs": hs if done else None, "hid": h, "hp": "", "away": a, "as": as_ if done else None, "aid": a, "ap": ""}
    return list(out.values())


def fetch_vleague(code, today=None):
    """2024-25 시즌과 2026-27 시즌부터. 그 밖의 시즌은 출처에 없다."""
    today = today or dt.date.today()
    need = {d: False for d in _days(dt.date(2024, 10, 19), dt.date(2025, 4, 10))}
    for y in range(2026, today.year + 1):
        for d in _days(dt.date(y, 10, 17), dt.date(y + 1, 4, 20)):
            if d <= (today + dt.timedelta(7)).isoformat():
                need[d] = d >= (today - dt.timedelta(3)).isoformat()  # 분당 30회 제한 안에서 끝나게

    def get(d):
        n = lambda x: int(x) if x not in (None, "") else None
        ev = _call(f"https://www.thesportsdb.com/api/v1/json/123/eventsday.php?d={d}&l={VLEAGUE[code]}", {"User-Agent": "sports-predictor/1.0"},
                   waits=(61, 61, 61), pause=2.3)["events"] or []
        return [{"start": e["strTimestamp"], "home": e["strHomeTeam"], "away": e["strAwayTeam"], "hs": n(e["intHomeScore"]), "as": n(e["intAwayScore"])} for e in ev]
    gaps = set()
    d = pd.DataFrame(parse_vleague(code, _blocks(RAW / f"games_{code}_days.csv", need, get, ROOT / "data" / "seed" / f"{code}_days.csv"), today, vleague_fix(code), gaps))
    gaps = [f"{x} {h} 대 {a}" for x, h, a in sorted(gaps)]
    (RAW / f"gaps_{code}.json").write_text(json.dumps(gaps, ensure_ascii=False), encoding="utf-8")
    if gaps:
        print(f"::warning::{code} 점수가 빠진 경기 {len(gaps)}개. data/vleague_fix.csv에 채우세요: {', '.join(gaps)}")
    _write(d.sort_values(["start", "id"]), RAW / f"games_{code}.csv")


FETCH = {"kbl": fetch_kbl, "wkbl": fetch_wkbl, "vleague_m": lambda t=None: fetch_vleague("vleague_m", t), "vleague_w": lambda t=None: fetch_vleague("vleague_w", t)}
