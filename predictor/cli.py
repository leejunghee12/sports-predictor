"""python -m predictor.cli <명령>"""
import argparse
import datetime as dt
import json
import pickle

import numpy as np
import pandas as pd

from . import data, evaluate, features
from . import adjust
from .adjust import live
from .engine import predict_match
from .model import Model
from .teams import ko, resolve

OUT = data.ROOT / "data"
BUNDLE, METRICS, LOG = OUT / "raw" / "bundle.pkl", OUT / "metrics.json", OUT / "predictions.jsonl"


def make_bundle(as_of=None):
    """as_of를 주면 그 날짜 이전 결과만 보고 학습한다(과거 시점 재현)."""
    res, fx = data.load()
    if as_of is not None:
        later = res[(res.date >= as_of) & res["div"].isin(data.LEAGUES)]
        fx = pd.concat([later[["div", "date", "home", "away", "season"]].assign(time=""), fx], ignore_index=True)
        res = res[res.date < as_of]
    f, st = features.build(res)
    return {"model": Model().fit(evaluate.training_set(f)), "state": st, "fixtures": fx,
            "through": str(res.date.max().date())}, f


def bundle():
    if not BUNDLE.exists():
        raise SystemExit("먼저 train을 실행하세요.")
    return pickle.loads(BUNDLE.read_bytes())  # 이 프로그램이 직접 만든 파일만 읽는다


def show(o):
    print(f"\n[{o['league']}] {o['date']} {o['time']}  {o['home_ko']} vs {o['away_ko']}")
    print(f"  승 {o['p'][0]:.1%} · 무 {o['p'][1]:.1%} · 패 {o['p'][2]:.1%}   예상 {o['score'][0]}-{o['score'][1]}"
          f"   기대득점 {o['lh']:.2f}-{o['la']:.2f}   (시뮬레이션 {o['sim_p'][0]:.1%}/{o['sim_p'][1]:.1%}/{o['sim_p'][2]:.1%})")
    for v in o["variables"]:
        print("  -", v)
    print("  멘트:", o["comment"])


def read_log():
    return [json.loads(l) for l in LOG.read_text(encoding="utf-8").splitlines()] if LOG.exists() else []


def cmd_fetch(_):
    bad = data.fetch()
    res, fx = data.load()
    print(f"결과 {len(res):,}경기 (최신 {res.date.max().date()}), 예정 {len(fx)}경기")
    if bad:
        print(f"받지 못한 파일 {len(bad)}개. 첫 오류: {bad[0][0]}: {bad[0][1]}")


def cmd_train(_):
    b, f = make_bundle()
    BUNDLE.write_bytes(pickle.dumps(b))
    m = {"through": b["through"], "weights": dict(zip(("poisson", "logistic", "boosting"), map(float, b["model"].w))),
         "rho": b["model"].rho, **evaluate.backtest(f)}
    METRICS.write_text(json.dumps(m, indent=1))
    s = m["same_matches"]
    print(f"검증 {m['model']['n']:,}경기  적중률 {m['model']['acc']:.1%}  정확한 스코어 {m['model']['exact']:.1%}")
    print(f"로그손실  모델 {s['model']['logloss']:.4f} / 배당 시장 {s['market']['logloss']:.4f} / 단순 기준 {m['baseline']['logloss']:.4f}")
    for g, v in sorted(m["importance"].items(), key=lambda t: -t[1]):
        print(f"  {features.GROUP_KO[g]:<12} {v:+.5f}")


def cmd_predict(a):
    b = make_bundle(pd.Timestamp(a.as_of))[0] if a.as_of else bundle()
    fx = b["fixtures"]
    if a.home:
        h, w = resolve(a.home), resolve(a.away)
        fx = fx[(fx.home == h) & (fx.away == w)]
    else:
        start = pd.Timestamp(a.start or a.as_of or fx.date.min())
        fx = fx[(fx.date >= start) & (fx.date < start + pd.Timedelta(days=a.days))]
        if a.league:
            fx = fx[fx["div"] == a.league]
    if fx.empty:
        raise SystemExit("해당 조건의 예정 경기가 없습니다.")
    ctxs = json.loads(open(a.context, encoding="utf-8").read()) if a.context else {}
    ctx = {tuple(resolve(t) for t in k.split(" vs ")): v for k, v in ctxs.items()}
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
        keep = {(o["season"], o["home"], o["away"], o["through"]): o for o in read_log()}
        for o in out:
            rec = {k: o[k] for k in ("season", "div", "date", "home", "away", "p", "score", "lh", "la")}
            rec |= {"through": b["through"], "made_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "replay": bool(a.as_of)}
            keep[(o["season"], o["home"], o["away"], b["through"])] = rec
        LOG.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep.values()), encoding="utf-8")
        print(f"{len(out)}경기 예측 저장")


def review():
    res, _ = data.load()
    act = {(int(r.season), r.home, r.away): r for r in res[res["div"].isin(data.LEAGUES)].itertuples()}
    latest = {}
    log = read_log()
    live_log = [o for o in log if not o["replay"] and (o["season"], o["home"], o["away"]) in act]
    for o in live_log or log:  # 실제 사전 예측이 하나라도 있으면 재현 예측은 섞지 않는다. 경기 전 최신 것만 채점
        k = (o["season"], o["home"], o["away"])
        if k in act and pd.Timestamp(o["through"]) < act[k].date and (k not in latest or o["through"] > latest[k]["through"]):
            latest[k] = o
    rows = []
    for k, o in latest.items():
        r, p = act[k], np.array(o["p"])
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


def cmd_review(_):
    r = review()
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
    b = bundle()
    h, w = resolve(a.home), resolve(a.away)
    fx = b["fixtures"][(b["fixtures"].home == h) & (b["fixtures"].away == w)]
    if fx.empty:
        raise SystemExit("예정 경기에 없습니다.")
    o = predict_match(b, fx.to_dict("records")[0])
    hg, ag = map(int, a.score.split("-"))
    r = live(o["lh"], o["la"], a.minute, hg, ag, a.red_home, a.red_away)
    print(f"{a.minute}분 {o['home_ko']} {hg}-{ag} {o['away_ko']}  승 {r['p'][0]:.1%} · 무 {r['p'][1]:.1%} · 패 {r['p'][2]:.1%}"
          f"  예상 최종 {r['score'][0]}-{r['score'][1]}")


def cmd_dashboard(a):
    b = bundle()
    fx = b["fixtures"]
    start = pd.Timestamp(a.start) if a.start else fx.date.min()
    fx = fx[(fx.date >= start) & (fx.date < start + pd.Timedelta(days=a.days))]
    if fx.empty:
        raise SystemExit("해당 기간의 예정 경기가 없습니다.")
    keep = ("div", "date", "time", "home_ko", "away_ko", "base_p", "base_lh", "base_la", "rho", "drivers", "form", "comment")
    ms = []
    for r in fx.to_dict("records"):
        o, lg = predict_match(b, r), b["state"].lg[r["div"]]
        ms.append({k: o[k] for k in keep} | {"home_adv": float(np.log(lg[0] / lg[1]))})
    rv = review()
    if rv:
        rv["replay"] = all(r["replay"] for r in rv["rows"])
        rv["through"] = max(r["through"] for r in rv["rows"])
        rv["rows"] = [{"date": r["date"], "home_ko": ko(r["home"]), "away_ko": ko(r["away"]),
                       **{k: r[k] for k in ("score", "actual", "p", "hit", "exact")}} for r in reversed(rv["rows"])]
    d = {"through": b["through"], "leagues": data.LEAGUES, "names": features.GROUP_KO, "matches": ms, "review": rv,
         "metrics": json.loads(METRICS.read_text()),
         "coef": {"absence": adjust.ABSENCE, "weather": adjust.WEATHER, "second_half": adjust.SECOND_HALF, "red": adjust.RED}}
    js = json.dumps(d, ensure_ascii=False).replace("</", "<\\/")
    t = (data.ROOT / "predictor" / "template.html").read_text(encoding="utf-8")
    (data.ROOT / "dashboard.html").write_text(t.replace("/*DATA*/null", js), encoding="utf-8")
    print(f"dashboard.html 생성 ({len(ms)}경기)")


def cmd_daily(_):
    """무인 실행용: 수집 -> 학습 -> 오늘 이후 예측 저장 -> 채점 -> 예측판."""
    before = json.loads(METRICS.read_text())["through"] if METRICS.exists() else ""
    cmd_fetch(None)
    through = str(data.load()[0].date.max().date())
    if through < before:  # 최신 소스를 못 받아 과거 자료로 되돌아간 경우
        raise SystemExit(f"중단: 받은 자료({through})가 기존({before})보다 오래됐습니다.")
    cmd_train(None)
    today = dt.datetime.now(dt.UTC).date().isoformat()
    for argv in (["predict", "--start", today, "--days", "5", "--save"], ["review"], ["dashboard", "--start", today, "--days", "18"]):
        try:
            main(argv)
        except SystemExit as e:  # 휴식기에는 예정 경기나 채점 대상이 없을 수 있다
            print(f"{argv[0]} 건너뜀: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="predictor")
    sp = ap.add_subparsers(required=True)
    sp.add_parser("fetch", help="데이터 갱신").set_defaults(f=cmd_fetch)
    sp.add_parser("train", help="학습 및 전진 검증").set_defaults(f=cmd_train)
    sp.add_parser("daily", help="수집부터 예측판까지 한 번에").set_defaults(f=cmd_daily)
    p = sp.add_parser("predict", help="예정 경기 예측")
    p.add_argument("home", nargs="?")
    p.add_argument("away", nargs="?")
    p.add_argument("--start")
    p.add_argument("--days", type=int, default=4)
    p.add_argument("--league", choices=list(data.LEAGUES))
    p.add_argument("--context", help="결장·날씨 등 JSON")
    p.add_argument("--as-of", help="이 날짜 이전 정보만으로 재현")
    p.add_argument("--save", action="store_true")
    p.set_defaults(f=cmd_predict)
    sp.add_parser("review", help="저장한 예측과 실제 결과 비교").set_defaults(f=cmd_review)
    d = sp.add_parser("dashboard", help="예측판 HTML 생성")
    d.add_argument("--start")
    d.add_argument("--days", type=int, default=10)
    d.set_defaults(f=cmd_dashboard)
    l = sp.add_parser("live", help="경기 중 재계산")
    l.add_argument("home")
    l.add_argument("away")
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
