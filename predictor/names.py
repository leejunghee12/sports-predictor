"""미국 리그 팀의 한국어 이름. 없으면 원래 이름을 그대로 쓴다."""
_CITY = """Atlanta 애틀랜타|Boston 보스턴|Brooklyn 브루클린|Charlotte 샬럿|Chicago 시카고|Cleveland 클리블랜드|Dallas 댈러스|Denver 덴버|Detroit 디트로이트|Golden State 골든스테이트|Houston 휴스턴|Indianapolis 인디애나폴리스|Indiana 인디애나|LA LA|Los Angeles LA|Memphis 멤피스|Miami 마이애미|Milwaukee 밀워키|Minnesota 미네소타|New Orleans 뉴올리언스|New York 뉴욕|Oklahoma City 오클라호마시티|Orlando 올랜도|Philadelphia 필라델피아|Phoenix 피닉스|Portland 포틀랜드|Sacramento 새크라멘토|San Antonio 샌안토니오|Toronto 토론토|Utah 유타|Washington 워싱턴|Connecticut 코네티컷|Las Vegas 라스베이거스|Vegas 베이거스|Seattle 시애틀|Anaheim 애너하임|Arizona 애리조나|Buffalo 버펄로|Calgary 캘거리|Carolina 캐롤라이나|Colorado 콜로라도|Columbus 콜럼버스|Edmonton 에드먼턴|Florida 플로리다|Montreal 몬트리올|Nashville 내슈빌|New Jersey 뉴저지|Ottawa 오타와|Pittsburgh 피츠버그|San Jose 산호세|St. Louis 세인트루이스|Tampa Bay 탬파베이|Vancouver 밴쿠버|Winnipeg 위니펙|Baltimore 볼티모어|Cincinnati 신시내티|Kansas City 캔자스시티|San Diego 샌디에이고|San Francisco 샌프란시스코|Texas 텍사스|Green Bay 그린베이|Jacksonville 잭슨빌|New England 뉴잉글랜드|Tennessee 테네시"""
_NICK = """Hawks 호크스|Celtics 셀틱스|Nets 네츠|Hornets 호니츠|Bulls 불스|Cavaliers 캐벌리어스|Mavericks 매버릭스|Nuggets 너기츠|Pistons 피스턴스|Warriors 워리어스|Rockets 로케츠|Pacers 페이서스|Clippers 클리퍼스|Lakers 레이커스|Grizzlies 그리즐리스|Heat 히트|Bucks 벅스|Timberwolves 팀버울브스|Pelicans 펠리컨스|Knicks 닉스|Thunder 선더|Magic 매직|76ers 세븐티식서스|Suns 선스|Trail Blazers 트레일블레이저스|Kings 킹스|Spurs 스퍼스|Raptors 랩터스|Jazz 재즈|Wizards 위저즈|Dream 드림|Sky 스카이|Sun 선|Wings 윙스|Valkyries 발키리스|Fever 피버|Aces 에이시스|Sparks 스파크스|Lynx 링스|Liberty 리버티|Mercury 머큐리|Storm 스톰|Mystics 미스틱스|Tempo 템포|Fire 파이어|Ducks 덕스|Bruins 브루인스|Sabres 세이버스|Flames 플레임스|Hurricanes 허리케인스|Blackhawks 블랙호크스|Avalanche 애벌랜치|Blue Jackets 블루재키츠|Stars 스타스|Red Wings 레드윙스|Oilers 오일러스|Panthers 팬서스|Wild 와일드|Canadiens 캐나디언스|Predators 프레더터스|Devils 데블스|Islanders 아일랜더스|Rangers 레인저스|Senators 세너터스|Flyers 플라이어스|Penguins 펭귄스|Sharks 샤크스|Kraken 크라켄|Blues 블루스|Lightning 라이트닝|Maple Leafs 메이플리프스|Mammoth 매머드|Canucks 커넉스|Golden Knights 골든나이츠|Capitals 캐피털스|Jets 제츠|Coyotes 코요테스|Diamondbacks 다이아몬드백스|Braves 브레이브스|Orioles 오리올스|Red Sox 레드삭스|Cubs 컵스|White Sox 화이트삭스|Reds 레즈|Guardians 가디언스|Rockies 로키스|Tigers 타이거스|Astros 애스트로스|Royals 로열스|Angels 에인절스|Dodgers 다저스|Marlins 말린스|Brewers 브루어스|Twins 트윈스|Mets 메츠|Yankees 양키스|Phillies 필리스|Pirates 파이리츠|Padres 파드리스|Giants 자이언츠|Mariners 매리너스|Cardinals 카디널스|Rays 레이스|Blue Jays 블루제이스|Nationals 내셔널스|Falcons 팰컨스|Ravens 레이븐스|Bills 빌스|Bears 베어스|Bengals 벵골스|Browns 브라운스|Cowboys 카우보이스|Broncos 브롱코스|Lions 라이언스|Packers 패커스|Texans 텍산스|Colts 콜츠|Jaguars 재규어스|Chiefs 치프스|Raiders 레이더스|Chargers 차저스|Rams 램스|Dolphins 돌핀스|Vikings 바이킹스|Patriots 패트리어츠|Saints 세인츠|Eagles 이글스|Steelers 스틸러스|49ers 포티나이너스|Seahawks 시호크스|Buccaneers 버커니어스|Titans 타이탄스|Commanders 커맨더스"""
_split = lambda s: dict(x.rsplit(" ", 1) for x in s.split("|"))
CITY, NICK = _split(_CITY), _split(_NICK)


def ko(name):
    if name == "Athletics":
        return "애슬레틱스"
    for c in sorted(CITY, key=len, reverse=True):
        if name.startswith(c + " ") and name[len(c) + 1:] in NICK:
            return f"{CITY[c]} {NICK[name[len(c) + 1:]]}"
    return name


def resolve(text, teams):
    t = text.strip().lower()
    exact = [n for n in teams if t in (n.lower(), ko(n).lower())]
    hits = exact or [n for n in teams if t in f"{n}|{ko(n)}".lower()]
    if len(hits) != 1:
        raise ValueError(f"팀을 특정할 수 없습니다: {text!r} 후보={[ko(h) for h in hits]}")
    return hits[0]
