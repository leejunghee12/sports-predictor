"""python -m predictor.cli <명령>"""
import argparse
import datetime as dt
import json
import os
import time
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import data, evaluate, features
from .names import ko as game_ko
from .names import resolve as resolve_game
from . import adjust, arena, espn, korea
from .adjust import live
from .engine import predict_match
from .model import Model
from .teams import ko, resolve

OUT = data.ROOT / "data"


class Soccer:
    """축구 자료 묶음. 유럽과 K리그는 경기 방식과 자료가 달라 모델과 기록을 따로 둔다."""

    def __init__(self, load, leagues, tag, first, rematch):
        self.load, self.leagues, self.first, self.rematch = load, leagues, first, rematch
        self.bundle = OUT / "raw" / f"bundle{tag}.pkl"
        self.metrics, self.log = OUT / f"metrics{tag}.json", OUT / f"predictions{tag}.jsonl"

    def key(self, season, home, away, date):
        """K리그는 한 시즌에 같은 홈 경기를 두 번 치르기도 해 날짜까지 넣어 구분한다."""
        return (int(season), home, away) + ((str(date)[:10],) if self.rematch else ())


EURO = Soccer(lambda: data.load(), data.LEAGUES, "", 2005, False)
KLEAGUE = Soccer(lambda: korea.load_kleague(), {"K1": "K리그1"}, "_kleague", 2014, True)


def kind(a):
    return KLEAGUE if getattr(a, "league", None) == "K1" else EURO


def find(k, fx, text):
    return resolve(text) if k is EURO else resolve_game(text, set(fx.home) | set(fx.away))


def make_bundle(as_of=None, k=EURO):
    """as_of를 주면 그 날짜 이전 결과만 보고 학습한다(과거 시점 재현)."""
    res, fx = k.load()
    if as_of is not None:
        later = res[(res.date >= as_of) & res["div"].isin(k.leagues)]
        fx = pd.concat([later[["div", "date", "home", "away", "season"]].assign(time=""), fx], ignore_index=True)
        res = res[res.date < as_of]
    f, st = features.build(res)
    return {"model": Model().fit(evaluate.training_set(f, k.first, k.leagues)), "state": st, "fixtures": fx,
            "through": str(res.date.max().date())}, f


def bundle(k=EURO):
    if not k.bundle.exists():
        raise SystemExit("먼저 train을 실행하세요.")
    return pickle.loads(k.bundle.read_bytes())  # 이 프로그램이 직접 만든 파일만 읽는다


def show(o):
    print(f"\n[{o['league']}] {o['date']} {o['time']}  {o['home_ko']} vs {o['away_ko']}")
    print(f"  승 {o['p'][0]:.1%} · 무 {o['p'][1]:.1%} · 패 {o['p'][2]:.1%}   예상 {o['score'][0]}-{o['score'][1]}"
          f"   기대득점 {o['lh']:.2f}-{o['la']:.2f}   (시뮬레이션 {o['sim_p'][0]:.1%}/{o['sim_p'][1]:.1%}/{o['sim_p'][2]:.1%})")
    for v in o["variables"]:
        print("  -", v)
    print("  멘트:", o["comment"])


def read_log(k=EURO):
    return [json.loads(l) for l in k.log.read_text(encoding="utf-8").splitlines()] if k.log.exists() else []


def cmd_fetch(_):
    bad = data.fetch()
    res, fx = data.load()
    print(f"결과 {len(res):,}경기 (최신 {res.date.max().date()}), 예정 {len(fx)}경기")
    if bad:
        print(f"받지 못한 파일 {len(bad)}개. 첫 오류: {bad[0][0]}: {bad[0][1]}")


def cmd_train(a):
    k = kind(a)
    b, f = make_bundle(k=k)
    k.bundle.write_bytes(pickle.dumps(b))
    m = {"through": b["through"], "weights": dict(zip(("poisson", "logistic", "boosting"), map(float, b["model"].w))),
         "rho": b["model"].rho, **evaluate.backtest(evaluate.training_set(f, k.first, k.leagues))}
    k.metrics.write_text(json.dumps(m, indent=1))
    s = m["same_matches"]
    print(f"검증 {m['model']['n']:,}경기  적중률 {m['model']['acc']:.1%}  정확한 스코어 {m['model']['exact']:.1%}")
    print(f"로그손실  모델 {m['model']['logloss']:.4f} / 단순 기준 {m['baseline']['logloss']:.4f}"
          + (f" / 같은 경기에서 모델 {s['model']['logloss']:.4f}, 배당 시장 {s['market']['logloss']:.4f}" if s else ""))
    for g, v in sorted(m["importance"].items(), key=lambda t: -t[1]):
        print(f"  {features.GROUP_KO[g]:<12} {v:+.5f}")


def cmd_predict(a):
    k = kind(a)
    b = make_bundle(pd.Timestamp(a.as_of), k)[0] if a.as_of else bundle(k)
    fx = b["fixtures"]
    if a.home:
        h, w = find(k, fx, a.home), find(k, fx, a.away)
        fx = fx[(fx.home == h) & (fx.away == w)]
    else:
        start = pd.Timestamp(a.start or a.as_of or fx.date.min())
        fx = fx[(fx.date >= start) & (fx.date < start + pd.Timedelta(days=a.days))]
        if a.league:
            fx = fx[fx["div"] == a.league]
    if fx.empty:
        raise SystemExit("해당 조건의 예정 경기가 없습니다.")
    ctxs = json.loads(open(a.context, encoding="utf-8").read()) if a.context else {}
    ctx = {tuple(find(k, b["fixtures"], t) for t in m.split(" vs ")): v for m, v in ctxs.items()}
    out = [predict_match(b, r, ctx.get((r["home"], r["away"]))) for r in fx.to_dict("records")]
    for o in out:
        show(o)
    unused = set(ctx) - {(o["home"], o["away"]) for o in out}
    if unused:
        print(f"\n경고: 예측 대상에 없어 쓰지 않은 변수 입력 {unused}")
    print(f"\n반영된 결과: {b['through']}까지")
    if (fx.date.max() - pd.Timestamp(b["through"])).days > 25:
        print("경고: 마지막 반영 결과와 경기일 사이가 25일을 넘습니다. 그사이 경기력 변화가 빠져 있습니다. fetch 후 train 하세요.")
    if a.save:
        keep = {(*k.key(o["season"], o["home"], o["away"], o["date"]), o["through"]): o for o in read_log(k)}
        for o in out:
            rec = {c: o[c] for c in ("season", "div", "date", "home", "away", "p", "score", "lh", "la")}
            rec |= {"through": b["through"], "made_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "replay": bool(a.as_of)}
            keep[(*k.key(o["season"], o["home"], o["away"], o["date"]), b["through"])] = rec
        k.log.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep.values()), encoding="utf-8")
        print(f"{len(out)}경기 예측 저장")


def review(k=EURO):
    res, _ = k.load()
    act = {k.key(r.season, r.home, r.away, r.date): r for r in res[res["div"].isin(k.leagues)].itertuples()}
    latest = {}
    log = [(k.key(o["season"], o["home"], o["away"], o["date"]), o) for o in read_log(k)]
    live_log = [(i, o) for i, o in log if not o["replay"] and i in act]
    for i, o in live_log or log:  # 실제 사전 예측이 하나라도 있으면 재현 예측은 섞지 않는다. 경기 전 최신 것만 채점
        if i in act and pd.Timestamp(o["through"]) < act[i].date and (i not in latest or o["through"] > latest[i]["through"]):
            latest[i] = o
    rows = []
    for i, o in latest.items():
        r, p = act[i], np.array(o["p"])
        y = 0 if r.hg > r.ag else 1 if r.hg == r.ag else 2
        rows.append({**o, "actual": [int(r.hg), int(r.ag)], "date": str(r.date.date()), "y": y, "hit": bool(p.argmax() == y),
                     "exact": o["score"] == [int(r.hg), int(r.ag)], "loss": float(-np.log(p[y])),
                     "goal_err": abs(o["lh"] - r.hg) + abs(o["la"] - r.ag)})
    if not rows:
        return None
    ps = np.array([r["p"] for r in rows])
    loss = np.array([r["loss"] for r in rows])
    ent = -(ps * np.log(ps)).sum(1)
    sd = np.sqrt(((ps * np.log(ps) ** 2).sum(1) - ent ** 2).sum())
    return {"rows": sorted(rows, key=lambda r: (r["date"], r["home"])), "n": len(rows), "acc": float(np.mean([r["hit"] for r in rows])),
            "expected_acc": float(ps.max(1).mean()), "exact": float(np.mean([r["exact"] for r in rows])),
            "logloss": float(loss.mean()), "expected_logloss": float(ent.mean()), "z": float((loss.sum() - ent.sum()) / sd),
            "goal_err": float(np.mean([r["goal_err"] for r in rows]) / 2)}


def cmd_review(a):
    r = review(kind(a))
    if not r:
        raise SystemExit("채점할 수 있는 저장된 예측이 없습니다.")
    print("과거 시점 재현 예측" if r["rows"][0]["replay"] else "경기 전에 저장한 예측")
    for x in r["rows"]:
        print(f"{'O' if x['hit'] else 'X'} {x['date']} {ko(x['home'])} {x['actual'][0]}-{x['actual'][1]} {ko(x['away'])}"
              f"  예상 {x['score'][0]}-{x['score'][1]}  ({x['p'][0]:.0%}/{x['p'][1]:.0%}/{x['p'][2]:.0%})")
    print(f"\n{r['n']}경기  적중률 {r['acc']:.1%} (모델이 예상한 적중률 {r['expected_acc']:.1%})  스코어 적중 {r['exact']:.1%}  팀당 득점 오차 {r['goal_err']:.2f}")
    print(f"로그손실 {r['logloss']:.3f} (모델 기대치 {r['expected_logloss']:.3f}, z={r['z']:+.1f})")
    print("모델 재검증 필요: 오차가 우연 범위를 벗어났습니다." if r["z"] > 2 else "오차는 우연 범위 안입니다.")


def cmd_live(a):
    k = kind(a)
    b = bundle(k)
    h, w = find(k, b["fixtures"], a.home), find(k, b["fixtures"], a.away)
    fx = b["fixtures"][(b["fixtures"].home == h) & (b["fixtures"].away == w)]
    if fx.empty:
        raise SystemExit("예정 경기에 없습니다.")
    o = predict_match(b, fx.to_dict("records")[0])
    hg, ag = map(int, a.score.split("-"))
    r = live(o["lh"], o["la"], a.minute, hg, ag, a.red_home, a.red_away)
    print(f"{a.minute}분 {o['home_ko']} {hg}-{ag} {o['away_ko']}  승 {r['p'][0]:.1%} · 무 {r['p'][1]:.1%} · 패 {r['p'][2]:.1%}"
          f"  예상 최종 {r['score'][0]}-{r['score'][1]}")


def _train(c):
    try:
        return arena.train(c)
    except (OSError, ValueError) as e:  # 한 종목의 자료가 모자라도 나머지는 갱신한다
        return e


def cmd_games_train(a):
    codes = a.sports or list(espn.all_sports())
    for c in list(codes):
        t = time.monotonic()
        try:
            if c in espn.SPORTS:
                try:
                    espn.fetch(c)
                except (OSError, KeyError, ValueError) as e:
                    if not (espn.RAW / f"games_{c}.csv").exists():
                        raise
                    print(f"::warning::{c} 수집 실패, 지난번 자료로 예측합니다: {e!r}")
                print(f"{c} 수집 {time.monotonic() - t:.0f}초", flush=True)
            espn.load(c)
        except (OSError, KeyError, ValueError) as e:  # 한 종목이 막혀도 나머지는 갱신한다
            print(f"::warning::{c} 수집 실패, 이번에는 건너뜁니다: {e!r}")
            codes.remove(c)
    out = json.loads(arena.METRICS.read_text()) if arena.METRICS.exists() else {}
    for c, r in zip(codes, Parallel(n_jobs=max(1, (os.cpu_count() or 2) - 1))(delayed(_train)(c) for c in codes)):
        if isinstance(r, Exception):
            print(f"::warning::{c} 학습을 건너뜁니다: {r}")
            continue
        if c in out and r["through"] < out[c]["through"]:
            raise SystemExit(f"중단: {c} 자료가 기존보다 오래됐습니다.")
        out[c] = r
        b = r["backtest"]
        print(f"{espn.all_sports()[c].ko}: " + (f"검증 {b['model']['n']:,}경기 적중률 {b['model']['acc']:.1%} (항상 홈 {b['baseline']['acc']:.1%}), 점수차 오차 {b['margin_mae']:.1f}"
              if b else "시즌이 4개 미만이라 검증하지 못했습니다."))
    arena.METRICS.write_text(json.dumps(out, indent=1))


def cmd_games(a):
    sp = espn.all_sports()[a.sport]
    _, ps = arena.upcoming(a.sport, a.days)
    if a.home:
        t = {o[k] for o in ps for k in ("home", "away")}
        h, w = resolve_game(a.home, t), resolve_game(a.away, t)
        ps = [o for o in ps if o["home"] == h and o["away"] == w]
    if not ps:
        raise SystemExit("해당 기간에 예정 경기가 없습니다.")
    for o in ps:
        t = pd.Timestamp(o["start"]).tz_convert("Asia/Seoul")
        print(f"\n[{sp.ko}] 한국 시간 {t:%m-%d %H:%M}  {o['home_ko']} vs {o['away_ko']}\n  홈 승 {o['p']:.1%} · 원정 승 {1-o['p']:.1%}   예상 {o['score'][0]}-{o['score'][1]}")
        print("  멘트:", o["comment"])
    if a.save:
        arena.save(ps)


def cmd_games_live(a):
    sp = espn.all_sports()[a.sport]
    mdl, ps = arena.upcoming(a.sport, 30)
    t = {o[k] for o in ps for k in ("home", "away")}
    h, w = resolve_game(a.home, t), resolve_game(a.away, t)
    o = next((o for o in ps if o["home"] == h and o["away"] == w), None)
    if not o:
        raise SystemExit("30일 안의 예정 경기에 없습니다.")
    x, y = map(int, a.score.split("-"))
    p = arena.live(sp, o, a.played, x, y, mdl.sd, mdl.disp)
    print(f"{a.played:g}{sp.unit} {o['home_ko']} {x}-{y} {o['away_ko']}  홈 승 {p:.1%} · 원정 승 {1-p:.1%}")


def cmd_games_review(a):
    for c, sp in espn.all_sports().items():
        r = arena.review(c) if a.sport in (None, c) and (espn.RAW / f"games_{c}.csv").exists() else None
        if r:
            print(f"{sp.ko}: {r['n']}경기 적중률 {r['acc']:.1%} (모델 기대 {r['expected_acc']:.1%}), 점수차 오차 {r['err']:.1f}"
                  + ("  모델 재검증 필요" if r["z"] > 2 else ""))


def games_payload():
    """예측판에 넣을 종목별 자료. 앞으로 열흘 안에 경기가 없는 종목은 쉬는 종목으로 표시."""
    out, idle, met = {}, [], json.loads(arena.METRICS.read_text()) if arena.METRICS.exists() else {}
    for c, sp in espn.all_sports().items():
        if c not in met or not (espn.RAW / f"bundle_{c}.pkl").exists():
            continue
        mdl, ps = arena.upcoming(c, 10)
        b = met[c]["backtest"]
        if not ps:
            idle.append({"name": sp.ko, "acc": b and b["model"]["acc"]})
            continue
        for o in ps:
            for k in ("sport", "season", "home", "away", "id"):
                del o[k]
        rv = arena.review(c)
        if rv:
            rv["rows"] = [{"start": r["start"], "home_ko": game_ko(r["home"]), "away_ko": game_ko(r["away"]),
                           **{k: r[k] for k in ("score", "actual", "p", "hit")}} for r in rv["rows"][:60]]
        out[c] = {"name": sp.ko, "count": sp.count, "length": sp.length, "unit": sp.unit, "pt": sp.pt, "sets": sp.sets, "starter": sp.starter,
                  "gaps": json.loads(g.read_text(encoding="utf-8")) if (g := espn.RAW / f"gaps_{c}.json").exists() else [],
                  "has_inj": (espn.RAW / f"injuries_{c}.json").exists(),
                  "sd": mdl.sd, "disp": mdl.disp, "through": met[c]["through"], "matches": ps[:80], "metrics": b, "review": rv}
    return out, idle


def soccer_payload(k, start, days):
    b = bundle(k)
    fx = b["fixtures"]
    start = pd.Timestamp(start) if start else fx.date.min()
    fx = fx[(fx.date >= start) & (fx.date < start + pd.Timedelta(days=days))]
    keep = ("div", "date", "time", "home_ko", "away_ko", "base_p", "base_lh", "base_la", "rho", "drivers", "form", "comment")
    ms = []
    for r in fx.to_dict("records"):
        o, lg = predict_match(b, r), b["state"].lg[r["div"]]
        ms.append({c: o[c] for c in keep} | {"home_adv": float(np.log(lg[0] / lg[1]))})
    rv = review(k)
    if rv:
        rv["replay"] = all(r["replay"] for r in rv["rows"])
        rv["through"] = max(r["through"] for r in rv["rows"])
        rv["rows"] = [{"date": r["date"], "home_ko": ko(r["home"]), "away_ko": ko(r["away"]),
                       **{c: r[c] for c in ("score", "actual", "p", "hit", "exact")}} for r in reversed(rv["rows"])]
    return {"through": b["through"], "leagues": k.leagues, "matches": ms, "review": rv, "metrics": json.loads(k.metrics.read_text())}


def cmd_dashboard(a):
    d = soccer_payload(EURO, a.start, a.days) | {
        "names": features.GROUP_KO,
        "coef": {"absence": adjust.ABSENCE, "weather": adjust.WEATHER, "second_half": adjust.SECOND_HALF, "red": adjust.RED}}
    ms = d["matches"]
    d["games"], d["idle"] = games_payload()
    d["game_names"], d["kleague"] = arena.GROUP_KO, None
    if KLEAGUE.bundle.exists():
        kl = soccer_payload(KLEAGUE, a.start, a.days)
        if kl["matches"]:
            d["kleague"] = kl
        else:
            d["idle"].append({"name": "K리그1", "acc": kl["metrics"]["model"]["acc"]})
    if not ms and not d["games"] and not d["kleague"]:
        raise SystemExit("해당 기간의 예정 경기가 없습니다.")
    js = json.dumps(d, ensure_ascii=False).replace("</", "<\\/")
    t = (data.ROOT / "predictor" / "template.html").read_text(encoding="utf-8")
    (data.ROOT / "dashboard.html").write_text(t.replace("/*DATA*/null", js), encoding="utf-8")
    print(f"dashboard.html 생성 ({len(ms)}경기)")


def cmd_daily(_):
    """무인 실행용: 수집 -> 학습 -> 오늘 이후 예측 저장 -> 채점 -> 예측판."""
    before = json.loads(EURO.metrics.read_text())["through"] if EURO.metrics.exists() else ""
    cmd_fetch(None)
    through = str(data.load()[0].date.max().date())
    if through < before:  # 최신 소스를 못 받아 과거 자료로 되돌아간 경우
        raise SystemExit(f"중단: 받은 자료({through})가 기존({before})보다 오래됐습니다.")
    main(["train"])
    try:
        korea.fetch_kleague()
        main(["train", "--league", "K1"])
    except (OSError, KeyError, ValueError) as e:
        print(f"::warning::K리그 수집 실패, 이번에는 건너뜁니다: {e!r}")
    main(["games-train"])
    for c in espn.all_sports():
        if (espn.RAW / f"bundle_{c}.pkl").exists():
            arena.save(arena.upcoming(c, 3)[1])
    main(["games-review"])
    today = dt.datetime.now(dt.UTC).date().isoformat()
    for argv in (["predict", "--start", today, "--days", "5", "--save"], ["review"],
                 ["predict", "--league", "K1", "--start", today, "--days", "5", "--save"], ["review", "--league", "K1"], ["dashboard", "--start", today, "--days", "18"]):
        try:
            main(argv)
        except (SystemExit, FileNotFoundError) as e:  # 휴식기에는 예정 경기나 채점 대상이 없을 수 있다
            print(f"{argv[0]} 건너뜀: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="predictor")
    sp = ap.add_subparsers(required=True)
    sp.add_parser("fetch", help="데이터 갱신").set_defaults(f=cmd_fetch)
    t = sp.add_parser("train", help="학습 및 전진 검증")
    t.add_argument("--league", choices=["K1"])
    t.set_defaults(f=cmd_train)
    sp.add_parser("daily", help="수집부터 예측판까지 한 번에").set_defaults(f=cmd_daily)
    p = sp.add_parser("predict", help="예정 경기 예측")
    p.add_argument("home", nargs="?")
    p.add_argument("away", nargs="?")
    p.add_argument("--start")
    p.add_argument("--days", type=int, default=4)
    p.add_argument("--league", choices=[*data.LEAGUES, "K1"])
    p.add_argument("--context", help="결장·날씨 등 JSON")
    p.add_argument("--as-of", help="이 날짜 이전 정보만으로 재현")
    p.add_argument("--save", action="store_true")
    p.set_defaults(f=cmd_predict)
    v = sp.add_parser("review", help="저장한 예측과 실제 결과 비교")
    v.add_argument("--league", choices=["K1"])
    v.set_defaults(f=cmd_review)
    g = sp.add_parser("games-train", help="농구·하키·야구 등 수집과 학습")
    g.add_argument("sports", nargs="*")
    g.set_defaults(f=cmd_games_train)
    g = sp.add_parser("games", help="농구·하키·야구 등 예측")
    g.add_argument("sport", choices=list(espn.all_sports()))
    g.add_argument("home", nargs="?")
    g.add_argument("away", nargs="?")
    g.add_argument("--days", type=int, default=2)
    g.add_argument("--save", action="store_true")
    g.set_defaults(f=cmd_games)
    g = sp.add_parser("games-live", help="경기 중 승리 확률")
    g.add_argument("sport", choices=list(espn.all_sports()))
    g.add_argument("home")
    g.add_argument("away")
    g.add_argument("--played", type=float, default=0, help="지난 시간(분 또는 이닝). 세트제는 생략")
    g.add_argument("--score", required=True)
    g.set_defaults(f=cmd_games_live)
    g = sp.add_parser("games-review", help="농구·하키·야구 등 채점")
    g.add_argument("sport", nargs="?")
    g.set_defaults(f=cmd_games_review)
    d = sp.add_parser("dashboard", help="예측판 HTML 생성")
    d.add_argument("--start")
    d.add_argument("--days", type=int, default=10)
    d.set_defaults(f=cmd_dashboard)
    l = sp.add_parser("live", help="경기 중 재계산")
    l.add_argument("home")
    l.add_argument("away")
    l.add_argument("--league", choices=["K1"])
    l.add_argument("--minute", type=int, required=True)
    l.add_argument("--score", required=True)
    l.add_argument("--red-home", type=int, default=0)
    l.add_argument("--red-away", type=int, default=0)
    l.set_defaults(f=cmd_live)
    a = ap.parse_args(argv)
    if getattr(a, "home", None) and not a.away:
        ap.error("두 팀을 모두 적으세요.")
    a.f(a)


if __name__ == "__main__":
    main()
