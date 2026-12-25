"""결장·환경 보정과 경기 중 재계산.

주의: 여기 계수는 데이터로 학습한 값이 아니라 '가정값'이다. 무료 공개 데이터에 과거 결장·라인업
기록이 없어 검증하지 못했다. 라인업 데이터를 확보하면 이 표를 학습값으로 교체해야 한다.
"""
import numpy as np

from .model import REGION, matrices, wdl

# 대체 선수와의 기량 차이가 100%일 때 log(기대득점) 변화: (팀 득점 감소, 팀 실점 증가)
ABSENCE = {"FW": (0.20, 0.02), "MF": (0.12, 0.08), "DF": (0.03, 0.12), "GK": (0.0, 0.15)}
WEATHER = {"정상": 0.0, "폭우": -0.05, "강풍": -0.05, "폭설": -0.08, "폭염": -0.03}  # 양 팀 득점
TRAVEL_PER_1000KM = -0.02   # 원정팀 득점
NEW_MANAGER = 0.0           # 효과 방향이 불확실하므로 기본 0, 변수로만 표시
SECOND_HALF = 0.56          # 전체 골 중 후반 비중
RED = (0.67, 1.20)          # 퇴장 1명당 (해당 팀 득점, 상대 득점) 배수


def validate(ctx):
    for a in ctx.get("absences", []):
        if a.get("side") not in ("home", "away") or a.get("role") not in ABSENCE:
            raise ValueError(f"결장 항목의 side(home/away)·role(FW/MF/DF/GK) 확인: {a}")
        for k in ("importance", "p_out", "replacement"):
            if not 0 <= a.get(k, 0) <= 1:
                raise ValueError(f"{k}는 0~1이어야 합니다: {a}")
    if ctx.get("weather", "정상") not in WEATHER:
        raise ValueError(f"weather는 {list(WEATHER)} 중 하나")
    return ctx


def shifts(ctx, out, home_adv):
    """out: 결장 여부 배열. 반환: (홈, 원정) log 기대득점 변화."""
    dh = da = WEATHER[ctx.get("weather", "정상")]
    da += TRAVEL_PER_1000KM * ctx.get("travel_km", 0) / 1000
    if ctx.get("neutral"):
        dh -= home_adv / 2
        da += home_adv / 2
    for a, o in zip(ctx.get("absences", []), out):
        gap = o * a["importance"] * (1 - a.get("replacement", 0.5))
        att, dfn = ABSENCE[a["role"]]
        if a["side"] == "home":
            dh, da = dh - att * gap, da + dfn * gap
        else:
            da, dh = da - att * gap, dh + dfn * gap
    return dh, da


def simulate(lh, la, rho, p, ctx=None, home_adv=0.25, n=20000, seed=0):
    """출전 불확실성을 매 회 추첨한 뒤 스코어를 추첨하는 몬테카를로.

    w는 결합 모델이 포아송 승무패를 얼마나 수정했는지로, 보정 후에도 유지한다.
    """
    ctx, rng = validate(ctx or {}), np.random.default_rng(seed)
    w = p / wdl(matrices(lh, la, rho))[0]
    ab = ctx.get("absences", [])
    draws = rng.random((n, len(ab))) < np.array([a.get("p_out", 1.0) for a in ab])
    cases, cnt = np.unique(draws, axis=0, return_counts=True) if ab else (np.zeros((1, 0)), [n])
    total, sims, eh, ea = 0, 0, 0.0, 0.0
    for c, k in zip(cases, cnt):
        dh, da = shifts(ctx, c, home_adv)
        h, a = lh * np.exp(dh), la * np.exp(da)
        m = matrices(h, a, rho)[0] * w[REGION]
        m /= m.sum()
        total = total + m * k / n
        sims = sims + rng.multinomial(k, m.ravel()).reshape(m.shape)
        eh, ea = eh + h * k / n, ea + a * k / n
    return {"matrix": total, "p": wdl(total[None])[0], "sim_p": wdl(sims[None] / n)[0], "lh": eh, "la": ea}


def live(lh, la, minute, hg, ag, red_h=0, red_a=0):
    """경기 중 승무패 확률과 최종 스코어표. minute은 0~90."""
    if not 0 <= minute <= 90:
        raise ValueError("minute은 0~90")
    left = SECOND_HALF + (1 - SECOND_HALF) * (45 - minute) / 45 if minute < 45 else SECOND_HALF * (90 - minute) / 45
    h = lh * left * RED[0] ** red_h * RED[1] ** red_a
    a = la * left * RED[0] ** red_a * RED[1] ** red_h
    m = matrices(h, a, 0.0)[0]
    d = np.subtract.outer(np.arange(len(m)) + hg, np.arange(len(m)) + ag)
    i, j = np.unravel_index(m.argmax(), m.shape)
    return {"p": [float(m[d > 0].sum()), float(m[d == 0].sum()), float(m[d < 0].sum())],
            "score": (int(i) + hg, int(j) + ag), "exp": (hg + h, ag + a)}
