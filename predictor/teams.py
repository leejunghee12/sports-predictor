"""openfootball 이름 -> (데이터셋 이름, 한국어 이름)."""
_RAW = """
AFC Bournemouth|Bournemouth|본머스
Arsenal FC|Arsenal|아스널
Aston Villa FC|Aston Villa|애스턴 빌라
Brentford FC|Brentford|브렌트퍼드
Brighton & Hove Albion FC|Brighton|브라이턴
Burnley FC|Burnley|번리
Chelsea FC|Chelsea|첼시
Coventry City FC|Coventry|코번트리
Crystal Palace FC|Crystal Palace|크리스털 팰리스
Everton FC|Everton|에버턴
Fulham FC|Fulham|풀럼
Hull City AFC|Hull|헐 시티
Ipswich Town FC|Ipswich|입스위치
Leeds United FC|Leeds|리즈
Liverpool FC|Liverpool|리버풀
Manchester City FC|Man City|맨체스터 시티
Manchester United FC|Man United|맨체스터 유나이티드
Newcastle United FC|Newcastle|뉴캐슬
Nottingham Forest FC|Nott'm Forest|노팅엄 포레스트
Sunderland AFC|Sunderland|선덜랜드
Tottenham Hotspur FC|Tottenham|토트넘
West Ham United FC|West Ham|웨스트햄
Wolverhampton Wanderers FC|Wolves|울버햄프턴
Athletic Club|Ath Bilbao|아틀레틱 빌바오
CA Osasuna|Osasuna|오사수나
Club Atlético de Madrid|Ath Madrid|아틀레티코 마드리드
Deportivo Alavés|Alaves|알라베스
Elche CF|Elche|엘체
FC Barcelona|Barcelona|바르셀로나
Getafe CF|Getafe|헤타페
Girona FC|Girona|지로나
Levante UD|Levante|레반테
Málaga CF|Malaga|말라가
RC Celta de Vigo|Celta|셀타 비고
RC Deportivo La Coruña|La Coruna|데포르티보 라코루냐
RCD Espanyol de Barcelona|Espanol|에스파뇰
RCD Mallorca|Mallorca|마요르카
Rayo Vallecano de Madrid|Vallecano|라요 바예카노
Real Betis Balompié|Betis|레알 베티스
Real Madrid CF|Real Madrid|레알 마드리드
Real Oviedo|Oviedo|레알 오비에도
Real Racing Club de Santander|Santander|라싱 산탄데르
Real Sociedad de Fútbol|Sociedad|레알 소시에다드
Sevilla FC|Sevilla|세비야
Valencia CF|Valencia|발렌시아
Villarreal CF|Villarreal|비야레알
1. FC Heidenheim 1846|Heidenheim|하이덴하임
1. FC Köln|FC Koln|쾰른
1. FC Union Berlin|Union Berlin|우니온 베를린
1. FSV Mainz 05|Mainz|마인츠
Bayer 04 Leverkusen|Leverkusen|레버쿠젠
Borussia Dortmund|Dortmund|도르트문트
Borussia Mönchengladbach|M'gladbach|묀헨글라트바흐
Eintracht Frankfurt|Ein Frankfurt|프랑크푸르트
FC Augsburg|Augsburg|아우크스부르크
FC Bayern München|Bayern Munich|바이에른 뮌헨
FC Schalke 04|Schalke 04|샬케
FC St. Pauli 1910|St Pauli|장크트파울리
Hamburger SV|Hamburg|함부르크
RB Leipzig|RB Leipzig|라이프치히
SC Freiburg|Freiburg|프라이부르크
SC Paderborn 07|Paderborn|파더보른
SV 07 Elversberg|Elversberg|엘버스베르크
SV Werder Bremen|Werder Bremen|브레멘
TSG 1899 Hoffenheim|Hoffenheim|호펜하임
VfB Stuttgart|Stuttgart|슈투트가르트
VfL Wolfsburg|Wolfsburg|볼프스부르크
AC Milan|Milan|AC 밀란
AC Monza|Monza|몬차
AC Pisa 1909|Pisa|피사
ACF Fiorentina|Fiorentina|피오렌티나
AS Roma|Roma|로마
Atalanta BC|Atalanta|아탈란타
Bologna FC 1909|Bologna|볼로냐
Cagliari Calcio|Cagliari|칼리아리
Como 1907|Como|코모
FC Internazionale Milano|Inter|인터 밀란
Frosinone Calcio|Frosinone|프로시노네
Genoa CFC|Genoa|제노아
Hellas Verona FC|Verona|베로나
Juventus FC|Juventus|유벤투스
Parma Calcio 1913|Parma|파르마
SS Lazio|Lazio|라치오
SSC Napoli|Napoli|나폴리
Torino FC|Torino|토리노
US Cremonese|Cremonese|크레모네세
US Lecce|Lecce|레체
US Sassuolo Calcio|Sassuolo|사수올로
Udinese Calcio|Udinese|우디네세
Venezia FC|Venezia|베네치아
AJ Auxerre|Auxerre|오세르
AS Monaco FC|Monaco|모나코
Angers SCO|Angers|앙제
ES Troyes AC|Troyes|트루아
FC Lorient|Lorient|로리앙
FC Metz|Metz|메스
FC Nantes|Nantes|낭트
Le Havre AC|Le Havre|르아브르
Le Mans FC|Le Mans|르망
Lille OSC|Lille|릴
OGC Nice|Nice|니스
Olympique Lyonnais|Lyon|리옹
Olympique de Marseille|Marseille|마르세유
Paris FC|Paris FC|파리 FC
Paris Saint-Germain FC|Paris SG|파리 생제르맹
RC Strasbourg Alsace|Strasbourg|스트라스부르
Racing Club de Lens|Lens|랑스
Stade Brestois 29|Brest|브레스트
Stade Rennais FC 1901|Rennes|렌
Toulouse FC|Toulouse|툴루즈
"""
_ROWS = [r.split("|") for r in _RAW.strip().splitlines()]
ALIAS = {r[0]: r[1] for r in _ROWS}
KO = {r[1]: r[2] for r in _ROWS}


def ko(name):
    return KO.get(name, name)


def resolve(text):
    """한국어/데이터셋/공식 이름 어느 것으로든 팀을 찾는다."""
    t = text.strip()
    for full, short, kr in _ROWS:
        if t.lower() in (full.lower(), short.lower(), kr.lower()):
            return short
    hits = [r[1] for r in _ROWS if t.lower() in (r[0] + "|" + r[1] + "|" + r[2]).lower()]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"팀을 특정할 수 없습니다: {text!r} 후보={hits}")


_FINAL = {"L": True, "M": True, "N": True, "R": True}


def josa(word, pair):
    """받침에 맞는 조사. pair 예: '은는', '이가', '을를', '과와'."""
    c = word[-1]
    if "가" <= c <= "힣":
        has = (ord(c) - 0xAC00) % 28 > 0
    else:
        has = _FINAL.get(c.upper(), False)
    return word + pair[0 if has else 1]
