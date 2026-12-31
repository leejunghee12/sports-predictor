"""한 경기 예측을 조립하고 한국어 분석 멘트를 만든다."""
import numpy as np
import pandas as pd

from .adjust import TRAVEL_PER_1000KM, simulate
from .data import LEAGUES as _LEAGUES
from .features import FEATURES, GROUP_KO, GROUPS
from .model import REGION
from .teams import josa, ko

LEAGUES = {**_LEAGUES, "K1": "K리그1"}


def form_text(log):
    w = sum(g > c for g, c, *_ in log)
    d = sum(g == c for g, c, *_ in log)
    return f"{w}승 {d}무 {len(log)-w-d}패"


def predict_match(bundle, fx, ctx=None):
    st, mdl = bundle["state"], bundle["model"]
    ctx = ctx or {}
    f = st.features(fx["div"], fx["date"], fx["season"], fx["home"], fx["away"])
    x = pd.DataFrame([f])
    lh, la, p, _ = mdl.predict(x)
    lh, la, p = float(lh[0]), float(la[0]), p[0]
    lg = st.lg[fx["div"]]
    r = simulate(lh, la, mdl.rho, p, ctx, home_adv=float(np.log(lg[0] / lg[1])))
    m = r["matrix"]
    top = [(int(i), int(j), float(m[i, j])) for i, j in (divmod(k, m.shape[1]) for k in np.argsort(-m, axis=None)[:5])]
    best = int(r["p"].argmax())
    c = np.where(REGION == best, m, 0)
    i, j = np.unravel_index(c.argmax(), c.shape)
    con = dict(zip(FEATURES, mdl.contributions(x)[0]))
    drivers = sorted(((g, float(sum(con[k] for k in cols))) for g, cols in GROUPS.items()), key=lambda t: -abs(t[1]))
    h, a = (st.team(fx[s], fx["div"], fx["season"]) for s in ("home", "away"))
    out = {
        "div": fx["div"], "league": LEAGUES[fx["div"]], "date": str(fx["date"].date()), "time": fx.get("time", ""),
        "season": int(fx["season"]), "home": fx["home"], "away": fx["away"],
        "home_ko": ko(fx["home"]), "away_ko": ko(fx["away"]),
        "p": [float(v) for v in r["p"]], "sim_p": [float(v) for v in r["sim_p"]], "base_p": [float(v) for v in p],
        "lh": r["lh"], "la": r["la"], "base_lh": lh, "base_la": la, "rho": mdl.rho,
        "score": [int(i), int(j)], "top": top,
        "over25": float(m[np.add.outer(range(len(m)), range(len(m))) > 2].sum()), "btts": float(m[1:, 1:].sum()),
        "drivers": drivers, "elo": [h.elo, a.elo], "form": [form_text(h.log), form_text(a.log)],
        "recent": [list(h.log), list(a.log)], "rest": [f["rest_h"], f["rest_a"]], "ctx": ctx,
    }
    out["variables"], out["comment"] = variables(out), comment(out, lead(f, h.log, a.log, float(np.log(lg[0] / lg[1]))))
    return out


def lead(f, hl, al, adv):
    """요소별로 실제 기록이 앞선 쪽(+ 홈, - 원정, 0 엇갈림). 계수 방향만 보고 사실과 다른 멘트를 하지 않기 위한 값."""
    pts = lambda g: sum(3 * (x > y) + (x == y) for x, y, *_ in g)
    r = np.sign([f["f5"], f["f10"], pts(hl) - pts(al)])
    return {"elo": f["elo_diff"], "rating": f["xg_lh"] - f["xg_la"] + f["g_lh"] - f["g_la"] - 2 * adv, "form": r[0] if (r == r[0]).all() else 0,
            "venue": f["home_res"] - f["away_res"], "h2h": f["h2h"], "schedule": f["rest_diff"], "change": 0}


def variables(o):
    v = []
    for g, c in o["drivers"][:3]:
        if abs(c) >= 0.03:
            v.append(f"{GROUP_KO[g]}: {o['home_ko'] if c > 0 else o['away_ko']} 우위 (기대득점 비율 {np.exp(abs(c)):.2f}배)")
    for a in o["ctx"].get("absences", []):
        team = o["home_ko"] if a["side"] == "home" else o["away_ko"]
        v.append(f"{team} {a['player']}({a['role']}) 결장 확률 {a.get('p_out', 1):.0%}")
    if o["ctx"].get("weather", "정상") != "정상":
        v.append(f"날씨: {o['ctx']['weather']}")
    if o["ctx"].get("neutral"):
        v.append("중립 경기장")
    if o["ctx"].get("travel_km"):
        v.append(f"원정 이동 {o['ctx']['travel_km']:.0f}km (득점 {np.exp(TRAVEL_PER_1000KM*o['ctx']['travel_km']/1000)-1:+.1%})")
    if o["ctx"].get("new_manager"):
        v.append(f"감독 교체: {o['ctx']['new_manager']} (수치 미반영)")
    if o["p"][1] >= 0.28:
        v.append(f"무승부 가능성 {o['p'][1]:.0%}로 높은 편")
    return v


def comment(o, ld):
    H, A, p = o["home_ko"], o["away_ko"], o["p"]
    k = int(np.argmax(p))
    gap = abs(p[0] - p[2])
    s = [f"{o['league']}, {H} 대 {A}."]
    if gap < 0.08:
        s.append(f"{H} {p[0]:.0%}, {A} {p[2]:.0%}로 어느 쪽 우세라고 말하기 어려운 박빙입니다.")
    else:
        fav = H if p[0] > p[2] else A
        tone = "확실한 우세" if gap > 0.45 else "우세" if gap > 0.2 else "근소한 우세"
        s.append(f"승리 확률 {max(p[0], p[2]):.0%}로 {josa(fav, '이가')} {tone}입니다.")
    if o["recent"][0] and o["recent"][1]:
        s.append(f"최근 5경기 {josa(H, '은는')} {o['form'][0]}, {josa(A, '은는')} {o['form'][1]}를 기록했습니다.")
    sign = 1 if p[0] >= p[2] else -1
    fav, dog = (H, A) if sign > 0 else (A, H)
    pro = next((g for g, c in o["drivers"] if c * sign >= 0.03 and ld[g] * sign > 0), None)
    con = next((g for g, c in o["drivers"] if c * sign <= -0.03 and ld[g] * sign < 0), None)
    if pro:
        s.append(f"{GROUP_KO[pro]}에서 {josa(fav, '이가')} 앞서는 점이 가장 큰 근거입니다.")
    elif sign > 0:
        s.append(f"{josa(H, '은는')} 뚜렷한 전력 우위보다 홈 이점에 기대는 경기입니다.")
    if con and gap < 0.2:
        s.append(f"반면 {GROUP_KO[con]}에서는 {josa(dog, '이가')} 낫습니다.")
    out = [a for a in o["ctx"].get("absences", []) if a.get("p_out", 1) >= 0.5]
    if out:
        s.append("결장 변수로 " + ", ".join(f"{H if a['side'] == 'home' else A}의 {a['player']}" for a in out) + " 공백을 지켜봐야 합니다.")
    s.append(f"기대득점은 {o['lh']:.1f} 대 {o['la']:.1f}, "
             + (f"{'홈 승' if k == 0 else '무승부' if k == 1 else '원정 승'} 기준 유력 스코어는 {o['score'][0]}-{o['score'][1]}입니다."))
    if p[k] < 0.5:
        s.append(f"다만 이 결과가 빗나갈 확률이 {1-p[k]:.0%}로 더 큽니다.")
    return " ".join(s)
