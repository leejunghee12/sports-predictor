# 축구 승부 예측 엔진

유럽 5대 리그의 승·무·패 확률, 예상 스코어, 주요 변수, 중계 멘트를 만들고 실제 결과로 채점한다.

    pip install -r requirements.txt
    python -m predictor.cli fetch                 # 데이터 갱신
    python -m predictor.cli train                 # 학습 + 시즌별 전진 검증 (약 40초)
    python -m predictor.cli predict --save        # 다음 경기 예측, 채점용으로 저장
    python -m predictor.cli predict 아스널 리즈 --context data/context.example.json
    python -m predictor.cli live 아스널 리즈 --minute 65 --score 0-1 --red-away 1
    python -m predictor.cli review                # 저장한 예측 채점, 재검증 필요 여부
    python -m predictor.cli dashboard             # dashboard.html 생성
    python -m pytest -q

## 매일 자동 갱신

`.github/workflows/daily.yml`이 매일 05:12 UTC(한국 시간 14:12)에 `daily` 명령을 실행하고
예측 기록, 검증 성적, `dashboard.html`을 커밋한다. Actions 탭에서 직접 실행할 수도 있다.
받은 자료가 기존보다 오래됐으면 아무것도 바꾸지 않고 실패로 끝난다.

## 구조

| 파일 | 역할 |
|---|---|
| data.py | 수집·병합 (football-data.co.uk > GitHub 통합 CSV > openfootball) |
| features.py | 경기 전 정보만으로 Elo, 공격·수비 효율, 최근 5·10·20경기, 홈·원정, 상대 전적, 일정 계산 |
| model.py | 포아송(Dixon-Coles) + 로지스틱 + 그래디언트 부스팅 결합 |
| adjust.py | 결장·날씨·이동·중립 보정, 몬테카를로, 경기 중 재계산 |
| engine.py | 예측 조립, 주요 변수, 중계 멘트 |
| evaluate.py | 전진 검증, 배당 시장 비교, 요소별 중요도 |

## 한계

- 결장·라인업·날씨·이동 거리는 자동 수집하지 않는다. `--context` JSON으로 넣는다.
- `adjust.py`의 결장·날씨·이동·퇴장 계수는 가정값이며 검증하지 못했다.
- 기대 득점은 유효슛·슈팅 수로 만든 근사치다.
- 휴식일은 리그 경기만으로 계산한다(컵대회·유럽대항전 제외).
- 전술적 상성과 감독 교체는 수치에 반영하지 않는다.
- 배당 시장보다 정확하지 않다. 베팅 근거로 쓰지 말 것.
