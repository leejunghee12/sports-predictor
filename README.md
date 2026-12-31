# 스포츠 승부 예측 엔진

축구(유럽 5대 리그·K리그1), 농구(NBA·WNBA·KBL·WKBL), 배구(V리그), 아이스하키(NHL), 야구(MLB), 미식축구(NFL)의 승리 확률,
예상 스코어, 주요 변수, 중계 멘트를 만들고 실제 결과로 채점한다. 다른 종목은 CSV로 추가한다.

    python -m predictor.cli daily                          # 전 종목 수집·학습·예측·채점·예측판
    python -m predictor.cli games nba                      # 이틀 안의 NBA 예측과 중계 멘트
    python -m predictor.cli games-live nba 닉스 스퍼스 --played 36 --score 88-80
    python -m predictor.cli games-review                   # 농구·하키·야구·미식축구 채점

## 국내 리그

| 리그 | 상태 |
|---|---|
| KBL | KBL 공식 사이트에서 자동 수집 (2005-06 시즌부터) |
| K리그1 | K리그 공식 사이트에서 자동 수집 (2013년부터, K리그2는 승격팀 평가에만 사용). 명령에 `--league K1` |
| KBO | 공식 사이트가 robots.txt로 자동 수집을 금지해 넣지 않았다. CSV 필요 |
| WKBL | 연맹 기록 사이트인 WKBL 데이터랩에서 자동 수집 (2017-18 시즌부터) |
| V리그 남·여 | TheSportsDB 공개 API에서 자동 수집. 2024-25 시즌과 2026-27 시즌만 있고, 이용자가 입력하는 자료라 빠진 경기가 있을 수 있다. 남녀 경기를 합쳐 계수를 학습한다 |

V리그 자료에 점수가 빠진 경기는 `data/vleague_fix.csv`에 보도 기사 링크와 함께 채운다. 새로 빠진 경기는 Actions 로그의 경고와 예측판 맨 아래에 나온다.

KBL, K리그, WKBL 주소는 문서로 공개된 API가 아니라 사이트 화면이 쓰는 것이다. 예고 없이 바뀔 수 있고,
방송에 쓰기 전에 연맹의 이용 조건을 확인해야 한다.

## 종목 추가 (KBO 등)

`data/custom/`에 설정이 준비돼 있다. 같은 이름의 CSV를 넣고 `games-train`을 실행하면 된다.
예: `data/custom/kbo.csv`

    date,season,home,away,hs,as
    2026-09-03,2026,LG,두산,5,3
    2027-04-03,2027,KIA,삼성,,

`hs`,`as`는 홈·원정 점수(배구는 세트 수)이고, 예정 경기는 비워 둔다. 최소 200경기, 검증에는 4시즌 이상이 필요하다.
선택 열: `neutral`(중립 1), `post`(플레이오프 1), `hp`,`ap`(홈·원정 선발투수).
새 종목은 `kbo.json`을 본떠 설정 파일을 하나 더 만든다.

## 축구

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
| korea.py | KBL, WKBL, V리그, K리그 수집 |
| espn.py, arena.py, names.py | 농구·하키·야구·미식축구·추가 종목의 수집, 예측 엔진, 한국어 팀 이름 |
| evaluate.py | 전진 검증, 배당 시장 비교, 요소별 중요도 |

## 한계

- 농구·하키·야구·미식축구 자료는 ESPN의 비공식 공개 주소에서 받는다. 예고 없이 막히거나 바뀔 수 있다.
- 부상자 명단은 화면과 멘트에만 나오고 확률에는 반영되지 않는다. 선발투수·골리는 반영된다.

- 결장·라인업·날씨·이동 거리는 자동 수집하지 않는다. `--context` JSON으로 넣는다.
- `adjust.py`의 결장·날씨·이동·퇴장 계수는 가정값이며 검증하지 못했다.
- 기대 득점은 유효슛·슈팅 수로 만든 근사치다.
- 휴식일은 리그 경기만으로 계산한다(컵대회·유럽대항전 제외).
- 전술적 상성과 감독 교체는 수치에 반영하지 않는다.
- 배당 시장보다 정확하지 않다. 베팅 근거로 쓰지 말 것.
