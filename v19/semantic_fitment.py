"""Fitment names used in Russian listings for motor vehicle parts."""
import re
import unicodedata
from functools import lru_cache


# Within each make, the spelling before '=' is the canonical model code.
# Distinct models remain distinct even if a component is sometimes interchangeable.
MAKES = {
    "lada лада ваз vaz": "приора=приору,приоры,priora калина=калину,калины,kalina гранта=гранту,гранты,granta веста=весту,весты,vesta ларгус=largus нива=ниву,нивы,niva ока=оку,оки xray=иксрей",
    "уаз uaz": "патриот=патриота,patriot хантер=хантера,hunter буханка=буханку,буханки",
    "газ gaz газель газели газелъ": "газель=газели,газели,газелъ,gazel соболь=соболя,sobol волга=волгу,волги,volga",
    "bmw бмв бмвшный": "",
    "mercedes мерседес mersedes benz": "sprinter=спринтер,спринтера vito=вито actros=актрос atego=атего",
    "toyota тойота тойоты тоета тойоту": "camry=камри corolla=королла,короллу,короллы,корола mark2=марк2 prius=приус,приуса avensis=авенсис,авенсиса rav4=рав4,рав-4,рав_4,rav_4 landcruiser=land_cruiser,ленд_крузер,лендкрузер highlander=хайлендер hilux=хайлюкс crown=краун vitz=витц yaris=ярис estima=эстима caldina=калдина,калдину,калдины carina=карина,карину ipsum=ипсум",
    "honda хонда хонду хонды": "civic=цивик,сивик,цивика accord=аккорд,аккорда crv=срв,црв,cr_v,ср_в fit=фит pilot=пилот stream=стрим freed=фрид odyssey=одиссей",
    "nissan ниссан ниссану ниссане нисан": "qashqai=кашкай,кашкаи,кашкая almera=альмера,альмеру,альмеры xtrail=x_trail,икстрейл,хтрейл,икс_трейл teana=теана,теану,теаны juke=джук tiida=тиида,тииду,тииды primera=примера,примеру patrol=патрол,патруль terrano=террано murano=мурано navara=навара pathfinder=патфайндер note=ноут",
    "mazda мазда мазды мазду": "cx5=cx_5,сх5,сх_5 cx7=cx_7,сх7,сх_7 cx9=cx_9,сх9,сх_9 demio=демио familia=фамилия,фамилию premacy=премаси",
    "subaru субару": "forester=форестер,форестера impreza=импреза,импрезу legacy=легаси outback=аутбек,аутбэк tribeca=трибека",
    "mitsubishi мицубиси митсубиси мицубиши": "lancer=лансер,ланцер,лансера pajero=паджеро,паджера outlander=аутлендер,аутландер,аутлендера galant=галант,галанта asx=асх colt=кольт delica=делика,делику carisma=каризма",
    "suzuki сузуки судзуки": "vitara=витара,витару,витары jimny=джимни swift=свифт ignis=игнис sx4=сх4",
    "renault рено": "logan=логан,логана duster=дастер,дастера sandero=сандеро megane=меган,мегана fluence=флюенс,флюенса kaptur=каптур,каптура koleos=колеос symbol=симбол scenic=сценик laguna=лагуна,лагуну kangoo=кангу",
    "ford форд форда": "focus=фокус,фокуса fusion=фьюжн,фьюжен mondeo=мондео transit=транзит,транзита kuga=куга,кугу,куги fiesta=фиеста,фиесту,фиесты explorer=эксплорер mustang=мустанг",
    "volkswagen фольксваген фольцваген фольксвагена vw": "passat=пассат,пассата golf=гольф,гольфа polo=поло tiguan=тигуан,тигуана touareg=туарег,туарега jetta=джетта,джетту,джетты caddy=кадди,кади transporter=транспортер,транспортера multivan=мультивен amarok=амарок bora=бора",
    "skoda шкода шкоды шкоду": "octavia=октавия,октавиа,октавию,октавии rapid=рапид,рапида fabia=фабия,фабию,фабии superb=суперб yeti=йети kodiaq=кодиак karoq=карок",
    "audi ауди": "allroad=олроуд",
    "hyundai хендай хундай хендэ хенде": "solaris=солярис,соляриса accent=акцент,акцента sonata=соната,сонату,сонаты elantra=элантра,элантру,элантры creta=крета,крету,креты tucson=туссан,туксон getz=гетц,гетца porter=портер,портера starex=старекс santafe=santa_fe,сантафе,санта_фе matrix=матриц",
    "kia киа кия": "rio=рио sportage=спортейдж,спортаж,спортидж ceed=сид,сида sorento=соренто cerato=церато picanto=пиканто optima=оптима,оптиму,оптимы spectra=спектра,спектру,спектры soul=соул carnival=карнивал mohave=мохав seltos=селтос",
    "chevrolet шевроле": "cruze=круз,круза lacetti=лачетти aveo=авео cobalt=кобальт,кобальта captiva=каптива,каптиву,каптивы lanos=ланос,ланоса orlando=орландо spark=спарк tahoe=тахо",
    "opel опель опеля": "astra=астра,астру,астры vectra=вектра,вектру,вектры corsa=корса,корсу,корсы zafira=зафира,зафиру,зафиры insignia=инсигния,инсигнию mokka=мокка",
    "peugeot пежо": "partner=партнер boxer=боксер",
    "citroen ситроен": "berlingo=берлинго jumper=джампер",
    "volvo вольво": "",
    "fiat фиат": "ducato=дукато doblo=добло albea=альбеа",
    "chery чери черри": "tiggo=тигго,тиго,tigo",
    "geely джили": "emgrand=эмгранд coolray=кулрей tugella=тугелла",
    "haval хавал хавейл": "jolion=джолион",
    "ssangyong сангйонг санг_енг": "actyon=актион,актиона kyron=кайрон,кайрона rexton=рекстон",
    "daewoo дэу деу": "nexia=нексия,нексию,нексии matiz=матиз,матиза",
    "lexus лексус": "",
}

MAKE = {}
MODEL = {}
for names, models in MAKES.items():
    make = names.split()[0]
    for alias in names.split():
        MAKE[alias] = make
    for group in models.split():
        model, _, variants = group.partition("=")
        for alias in [model, *variants.split(",")]:
            if alias:
                MODEL[alias] = (make, model)

BODY = {"bmw": "e30 e34 e36 e38 e39 e46 e53 e60 e61 e65 e66 e70 e71 e81 e82 e83 e84 e87 e90 e91 e92 e93 f01 f02 f07 f10 f11 f15 f16 f20 f21 f22 f25 f26 f30 f31 f32 f34 f36 f48 g01 g02 g05 g06 g07 g11 g12 g20 g21 g30 g31",
        "mercedes": "w124 w126 w129 w140 w163 w164 w166 w168 w169 w176 w190 w201 w202 w203 w204 w205 w210 w211 w212 w213 w220 w221 w222 w245 w246 w251 w463 w638 w639 w906"}
LOOKALIKE = str.maketrans("аевксхтр", "aebkcxtr")
CHASSIS = {v: (k, v) for k, codes in BODY.items() for v in codes.split()}
NUM_MODELS = {
    "lada": r"(?:21(?:0[1-9]|[1-37][0-9])|2121[34])",
    "peugeot": r"(?:10[678]|20[5678]|30[678]|40[5678]|50[578]|[235]008)",
    "mazda": r"[236]",
    "audi": r"(?:[aq][1-8]|80|100)",
    "volvo": r"(?:s(?:40|60|70|80|90)|v(?:40|50|60|70|90)|xc(?:40|60|70|90))",
    "citroen": r"(?:c[1-8])", "bmw": r"(?:x[1-7])",
    "haval": r"(?:f7x?|h[569])",
}
GENERATIONS = {**{str(i): str(i) for i in range(1, 11)},
               **dict(zip("i ii iii iv v vi vii viii ix x".split(), map(str, range(1, 11))))}
TOKEN = re.compile(r"[а-яa-z0-9]+")
WHEEL = re.compile(r"\b(?:шин[а-я]*|кол[её]с[а-я]*|покрыш[а-я]*|резин(?:а|у|ы)|(?:литые|штампованные|легкосплавные) диски)\b")
PART = [re.compile(r"\b(?:" + s + ")") for s in (
    "бампер", "крыл[оьаья]", "двер[ьица]|дверн", "фар[ауыо]|блокфар",
    "фонар", "зеркал", "капот", "радиатор", "стартер", "генератор", "суппорт",
    "амортизатор|стойк", "подрамник", "ступиц", "рычаг", "рулев|рейк",
    "сиден|сидуш|кресл", "панел|приборк", "двигател|мотор(?!чик)|двс\b",
    "акпп|мкпп|коробк|кпп\b", "насос|помп", "крышк", "решетк", "балк",
    "бак\b|бензобак", "коллектор", "турбин", "кардан", "привод", "порог",
    "форсунк", "датчик", "глушител", "разбор", "подкрыл", "замок", "усилител")]


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")


def parse(text):
    tokens = TOKEN.findall(text)
    vehicles = set()
    makes = set()
    for i, t in enumerate(tokens):
        j = i + 1
        following = tokens[j] if j < len(tokens) else ""
        key = t
        if t+"_"+following in MODEL:
            key = t+"_"+following
            j += 1
        pair = MODEL.get(key)
        if t in MAKE:
            make = MAKE[t]
            makes.add(make)
            code = following.translate(LOOKALIKE)
            if make in NUM_MODELS and re.fullmatch(NUM_MODELS[make], code):
                pair = make, code
                j += 1
        if (body := CHASSIS.get(t.translate(LOOKALIKE))):
            pair = body
        if pair:
            gen = tokens[j] if j < len(tokens) else ""
            generation = GENERATIONS.get(gen, "")
            if pair[1] in ("passat", "astra", "vectra", "octavia"):
                translated = gen.translate(LOOKALIKE)
                if re.fullmatch(r"[ba][3-9]", translated):
                    generation = translated
            makes.add(pair[0])
            vehicles.add((pair[0], pair[1], generation))
    return makes, vehicles


@lru_cache(maxsize=40000)
def request(text):
    text = normalize(text)
    if WHEEL.search(text):
        return None
    makes, vehicles = parse(text)
    if len(vehicles)>1 or len(makes)>1 or not makes:
        return None
    part = tuple(i for i, regex in enumerate(PART) if regex.search(text))
    if not vehicles and not part:
        return None
    return next(iter(makes)), next(iter(vehicles), None), part


@lru_cache(maxsize=80000)
def offered(text):
    text = normalize(text)
    makes, vehicles = parse(text)
    return text, makes, vehicles


def evidence(wanted, title):
    make, vehicle, parts = wanted
    text, makes, models = offered(title)
    shared = [model for model in models if vehicle and model[:2] == vehicle[:2]]
    if vehicle:
        exact = any(not vehicle[2] or m[2] == vehicle[2] for m in shared)
        # A same-model title without a generation leaves the fitment open.
        conflict = ((shared and all(m[2] and m[2] != vehicle[2] for m in shared)) or
                    (not shared and (any(m[0] == make for m in models) or (makes and make not in makes))))
    else:
        exact = make in makes
        conflict = makes and make not in makes
    if exact:
        return int(not parts or any(PART[p].search(text) for p in parts))
    return -1 if conflict else 0
