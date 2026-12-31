"""농구·하키·야구·미식축구 자료. ESPN 공개 JSON(비공식, 예고 없이 바뀔 수 있음)과 사용자 CSV."""
import concurrent.futures as cf
import dataclasses
import datetime as dt
import gzip
import json
import time
import urllib.request

import pandas as pd

from . import korea
from .data import RAW, ROOT

CUSTOM = ROOT / "data" / "custom"
BASE = "https://site.api.espn.com/apis/site/v2/sports/"


@dataclasses.dataclass
class Sport:
    ko: str
    path: str          # ESPN 경로. 빈 값이면 사용자 CSV
    first: int         # 수집 시작 연도
    months: tuple      # 경기가 있는 달
    k: float           # Elo 변동 폭
    lr: tuple          # 득실점 평점 학습률 (느림, 빠름)
    count: bool        # 저득점(골·점수를 셀 수 있는) 종목이면 이산 분포
    length: float      # 정규 경기 길이
    unit: str          # 길이 단위
    pt: str            # 득점 단위
    starter: str = ""  # 선발 선수 호칭
    sets: int = 0      # 세트제 종목이면 이기는 데 필요한 세트 수


SPORTS = {
    "nba": Sport("NBA 농구", "basketball/nba", 2010, (10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9), 6, (0.02, 0.07), False, 48, "분", "점"),
    "wnba": Sport("WNBA 농구", "basketball/wnba", 2010, (5, 6, 7, 8, 9, 10), 8, (0.03, 0.09), False, 40, "분", "점"),
    "nhl": Sport("NHL 아이스하키", "hockey/nhl", 2010, (10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9), 5, (0.012, 0.04), True, 60, "분", "골", "골리"),
    "mlb": Sport("MLB 야구", "baseball/mlb", 2010, (3, 4, 5, 6, 7, 8, 9, 10, 11), 3, (0.008, 0.025), True, 9, "이닝", "점", "투수"),
    "kbl": Sport("KBL 농구", "kbl", 2005, (), 6, (0.02, 0.07), False, 40, "분", "점"),
    "wkbl": Sport("WKBL 여자농구", "wkbl", 2017, (), 8, (0.03, 0.09), False, 40, "분", "점"),
    "vleague_m": Sport("V리그 남자부", "vleague_m", 2024, (), 10, (0.02, 0.07), False, 5, "세트", "세트", sets=3),
    "vleague_w": Sport("V리그 여자부", "vleague_w", 2024, (), 10, (0.02, 0.07), False, 5, "세트", "세트", sets=3),
    "nfl": Sport("NFL 미식축구", "football/nfl", 2004, (9, 10, 11, 12, 1, 2), 12, (0.04, 0.10), False, 60, "분", "점"),
}


def custom_sports():
    """data/custom/<이름>.json 설정 + 같은 이름의 .csv 로 종목을 추가한다."""
    out = {}
    for p in sorted(CUSTOM.glob("*.json")):
        c = json.loads(p.read_text(encoding="utf-8"))
        if p.stem in SPORTS or p.stem == "soccer":
            raise ValueError(f"이미 있는 종목 이름입니다: {p.stem}")
        if p.with_suffix(".csv").exists():
            out[p.stem] = Sport(c["name"], "", 0, (), c.get("k", 6), tuple(c.get("lr", (0.02, 0.07))), bool(c["count"]),
                                float(c["length"]), c["unit"], c["point"], c.get("starter", ""), int(c.get("sets", 0)))
    return out


def all_sports():
    return {**SPORTS, **custom_sports()}


def _json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
    for wait in (2, 6, 15, None):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                b = r.read()
            break
        except OSError as e:
            if wait is None or getattr(e, "code", 500) < 500 and e.code != 429:
                raise
            time.sleep(wait)
    return json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)


def parse(ev):
    """예선·시범경기를 뺀 경기 하나를 평평한 행으로."""
    c, s = ev["competitions"][0], ev["season"]
    t = {x["homeAway"]: x for x in c["competitors"]}
    if s.get("type") not in (2, 3, 5) or set(t) != {"home", "away"}:
        return None
    st = ev["status"]["type"]
    if st["name"] in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_SUSPENDED", "STATUS_FORFEIT"):
        return None
    r = {"id": ev["id"], "start": ev["date"], "season": s["year"], "post": int(s["type"] != 2),
         "neutral": int(bool(c.get("neutralSite"))), "done": int(bool(st.get("completed")))}
    for k in ("home", "away"):
        x = t[k]
        pr = [p for p in x.get("probables") or [] if p["name"].startswith("probableStarting")]
        r[k], r[k[0] + "s"] = x["team"]["displayName"], int(x["score"]) if r["done"] else None
        r[k[0] + "id"] = x["team"]["id"]
        r[k[0] + "p"] = pr[0]["athlete"]["displayName"] if pr else ""
    return r


def fetch(code, today=None):
    """처음에는 전체, 이후에는 지난달~다음 달만 다시 받는다."""
    if code in korea.FETCH:
        return korea.FETCH[code](today)
    sp, today = SPORTS[code], today or dt.date.today()
    path = RAW / f"games_{code}.csv"
    now = today.year * 12 + today.month - 1
    if path.exists():
        old = pd.read_csv(path, dtype={"id": str}, keep_default_na=False, na_values={"hs": [""], "as": [""]})
        last = old.loc[old.done == 1, "start"].max()
        first = min(now - 1, int(last[:4]) * 12 + int(last[5:7]) - 1)
    else:
        old, first = None, sp.first * 12
    months = [m for m in range(first, now + 2) if m % 12 + 1 in sp.months]
    url = lambda m: f"{BASE}{sp.path}/scoreboard?dates={m // 12}{m % 12 + 1:02d}&limit=1000"
    with cf.ThreadPoolExecutor(4) as ex:
        evs = [e for d in ex.map(lambda m: _json(url(m)), months) for e in d["events"]]
    new = pd.DataFrame([r for r in map(parse, evs) if r])
    if old is not None:
        # 다시 받은 달의 옛 일정은 버려 취소·변경된 경기가 남지 않게 한다
        lo = f"{first // 12}-{first % 12 + 1:02d}-02"
        old = old[(old.done == 1) | (old.start < lo)]
        new = pd.concat([new, old[~old.id.isin(new.id if len(new) else [])]])
    new = new.drop_duplicates("id").sort_values(["start", "id"])
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    tmp.replace(path)
    try:
        inj = _json(f"{BASE}{sp.path}/injuries")["injuries"]
        rows = {t["displayName"]: [{"name": i["athlete"]["displayName"], "pos": i["athlete"].get("position", {}).get("abbreviation", ""),
                                    "status": i["status"], "back": (i.get("details") or {}).get("returnDate", "")}
                                   for i in t["injuries"]] for t in inj}
        (RAW / f"injuries_{code}.json").write_text(json.dumps({"at": today.isoformat(), "teams": rows}, ensure_ascii=False), encoding="utf-8")
    except (OSError, KeyError) as e:
        print(f"{code} 부상자 명단을 받지 못했습니다: {e}")


def injuries(code):
    p = RAW / f"injuries_{code}.json"
    return json.loads(p.read_text(encoding="utf-8"))["teams"] if p.exists() else {}


def load(code):
    """(끝난 경기, 예정 경기). day는 현지(미국 동부 또는 한국) 경기일."""
    if code in SPORTS:
        d = pd.read_csv(RAW / f"games_{code}.csv", dtype={"id": str, "hid": str, "aid": str}, keep_default_na=False, na_values={"hs": [""], "as": [""]})
        d["start"] = pd.to_datetime(d["start"], utc=True, format="ISO8601")
        d["day"] = (d["start"] + pd.Timedelta(hours=9 if code in korea.FETCH else -5)).dt.tz_localize(None).dt.normalize()
        # 연고 이전·개명은 팀 ID로 이어 붙이고 가장 최근 이름을 쓴다
        names = dict(zip(pd.concat([d.hid, d.aid]), pd.concat([d.home, d.away])))
        names.update(zip(d.hid, d.home))
        d["home"], d["away"] = d.hid.map(names), d.aid.map(names)
        n = pd.concat([d.home, d.away]).value_counts()
        real = set(n[n >= (5 if code in korea.VLEAGUE else 40)].index)  # 올스타전 등 임시 팀 제외
        d = d[d.home.isin(real) & d.away.isin(real)]
    else:
        d = pd.read_csv(CUSTOM / f"{code}.csv", keep_default_na=False, na_values={"hs": [""], "as": [""]})
        d["day"] = pd.to_datetime(d["date"])
        d["start"] = d["day"].dt.tz_localize("Asia/Seoul").dt.tz_convert("UTC")
        for c, v in (("post", 0), ("neutral", 0), ("hp", ""), ("ap", "")):
            if c not in d:
                d[c] = v
        d["done"] = d[["hs", "as"]].notna().all(axis=1).astype(int)
        d["id"] = code + "-" + d["date"] + "-" + d["home"] + "-" + d["away"] + "-" + d.groupby(["date", "home", "away"]).cumcount().astype(str)
    d = d.rename(columns={"as": "as_"}).sort_values(["start", "id"]).reset_index(drop=True)
    res = d[d.done == 1].reset_index(drop=True)
    todo = d[(d.done == 0) & (d.start > res.start.max() - pd.Timedelta(days=3))].reset_index(drop=True)
    return res, todo
