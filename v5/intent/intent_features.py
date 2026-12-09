"""Static typed Russian query/title attributes, in the canonical candidate order."""
import ctypes
import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FIELDS=('brand product accessory condition variant generation code capacity length volume power size year color audience side season material').split()
# Each row represents interchangeable lexical forms. A suffix * denotes a
# prefix for productive Russian inflections. No labels enter these dictionaries.
RULES={
'brand':'''
apple эппл эпл айфон iphone ipad айпад макбук macbook airpods
samsung самсунг galaxy галакси
xiaomi ксиаоми сяоми редми redmi
huawei хуавей хуавэй
honor хонор
sony сони playstation плейстейшн
lenovo леново thinkpad
asus асус
acer асер
dell делл
msi мси
intel интел
nvidia нвидиа geforce geForce
amd амд ryzen райзен radeon
canon канон кэнон
nikon никон
bosch бош
dyson дайсон
ikea икеа
lg элджи
philips филипс
panasonic панасоник
adidas адидас
nike найк
puma пума
reebok рибок
gucci гуччи
chanel шанель
bmw бмв бэх*
mercedes мерседес мерс benz
audi ауди
volkswagen фольксваген vw ваг vag
toyota тойота тоёта
kia киа кия
hyundai хендай хундай хендэ
ford форд
renault рено
nissan ниссан нисан
honda хонда
mazda мазда
chevrolet шевроле
skoda шкода
lada лада ваз vaz
mitsubishi мицубиси митсубиси
peugeot пежо
opel опель
volvo вольво
subaru субару
suzuki сузуки
yamaha ямаха
kawasaki кавасаки
lego лего
xiaomi poco поко
''',
'product':'''
телефон* смартфон* iphone айфон* galaxy redmi pixel
планшет* ipad айпад
ноутбук* ноут netbook macbook макбук* thinkpad
компьютер* моноблок* пк
монитор*
телевизор* тв
видеокарт* rtx gtx radeon geforce
процессор* cpu ryzen
материнск* матплат*
клавиатур*
мышь мышка мышк*
наушник* гарнитур* airpods
колонк* акустик*
приставк* консоль ps5 ps4 playstation xbox
джойстик* геймпад* джостик*
фотоаппарат* фотокамер*
объектив*
принтер* мфу
холодильник*
стиральн* стиралк*
пылесос* роботпылесос*
микроволнов* свч
посудомоеч*
диван* софа кушетк*
кроват* кровать
матрас*
стул* табурет*
кресл*
стол столы стола столик*
шкаф* стеллаж*
комод*
коляск*
велосипед* велик
самокат*
лыж*
сноуборд*
кроссовк* кеды кед*
ботинк* ботильон*
сапог*
туфл* босоножк*
джинс* брюк* штаны
куртк* пуховик* парка
пальто плащ*
костюм*
платье платьиц*
свитер* джемпер* худи толстовк*
кофт* блуз*
сумк*
рюкзак*
шина шин* резин* покрышк*
диск* литые штамп*
колес* колёс*
двигател* мотор*
коробк* кпп акпп мкпп
бампер*
фара фары фару
фонар*
дверь двер*
крыло крыло* крылья
зеркал*
сиден* сидень*
решетк* решётк*
радиатор*
амортизатор* стойка стойки
стартер*
генератор*
подшипник*
ступиц*
карбюратор*
кардан*
суппорт*
рулева* рулев* руль
аромат духи парфюм*
квартир* студия студию
дом дома коттедж*
дача дачу
участок участк*
''',
'accessory':'''
чехол чехл* case бамперчехол
стекло пленк* плёнк*
зарядк* зарядн* блокпитания адаптер* зарядник*
кабель* провод* шнур*
корпус* крышк*
ремеш* браслет*
держател* подставк* крепеж* креплен*
аккумулятор* батаре* акб
сумк* кофр*
насадк*
картридж*
запчаст* разбор*
прокладк* уплотнител*
защит* накладк*
инструкц* руководств*
коробк* упаковк*
пульт*
фильтр*
диспле* экран* тачскрин*
кнопк* переключател*
''',
'condition':'''
новый новая новое новые нового новых запечатан* new нераспечат*
бу бэуш* подержан* пользов*
сломан* нерабоч* неисправ* донор* дефект*
восстанов* реф* refurbished
оригинал* original
реплик* копия копии аналог*
''',
'variant':'''
pro про
max макс
plus плюс
mini мини
ultra ультра
air эйр
lite лайт
super супер
ti
slim слим
se
fe
oled олед
digital диджитал
ретро retro
турбо turbo
''',
'color':'''
черн* чёрн* black
белы* белая белое белые white
серый серая серое серые gray grey
красн* red
синий синяя синие blue
голуб* cyan
зелен* зелён* green
желт* жёлт* yellow
розов* pink
фиолет* purple
бежев* beige
коричнев* brown
серебр* silver
золот* gold
прозрачн*
''',
'audience':'''
мужск* мужчи*
женск* женщин*
детск* ребен* ребён* детс*
мальчик*
девочк* девич*
подростк*
''',
'side':'''
левый левая левое левые левую left
правый правая правое правые правую right
передн* front
задни* задня* rear
''',
'season':'''
зимн* зима winter
летн* лето summer
демисез* весен* осенн*
всесез*
''',
'material':'''
кожан* кожа кожей
деревян* дерево массив*
металлич* металл железн*
стеклян* стекло
пластик* пластмасс*
серебрян* серебро
золотой золото
хлопок хлопков*
шерст* кашемир*
замш*
'''}
RAW=[val for name in FIELDS for val in (name+'_request_match',name+'_title_count')]+[
    'requested','stated','matches','contradictions','omitted','typed_agreement',
    'head_coverage','compat_coverage','compat_only_coverage','first_head','first_compat_only',
    'query_compat_clause','title_compat_clause','query_part','title_part','device_vs_accessory',
    'brand_only_compat','query_brand_compat','device_only_compat']
RANK=['typed_agreement','head_coverage','contradictions','compat_only_coverage','matches']
NAMES=RAW+[x+'_qpercentile' for x in RANK]

def load_kernel():
    so=HERE/'intent_kernel.so'
    src=HERE/'intent_kernel.cpp'
    if not so.exists() or so.stat().st_mtime<max(src.stat().st_mtime,(ROOT/'text_kernel.cpp').stat().st_mtime):
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    lib.intent_batch.argtypes=[ctypes.c_char_p,ctypes.c_size_t,np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),ctypes.c_int]
    lib.load_rules.argtypes=[ctypes.c_char_p,ctypes.c_size_t]
    records=[]
    for field,text in RULES.items():
        seen={}
        for i,line in enumerate(text.strip().splitlines(),1):
            # Keep repeated canonical entries under the same ID.
            first=line.split()[0].lower()
            tag=seen.setdefault(first,i)
            for term in line.lower().split():
                records.extend([f'{FIELDS.index(field)} {tag} {int(term.endswith("*"))}',term.rstrip('*')])
    dictionary=('\0'.join(records)+'\0').encode()
    assert lib.load_rules(dictionary,len(dictionary))==len(records)//2
    return lib

def parse(lib,queries,titles):
    data=('\0'.join(q+'\0'+t for q,t in zip(queries,titles))+'\0').encode()
    out=np.empty((len(queries),len(RAW)),dtype=np.float32)
    assert lib.intent_batch(data,len(data),out,len(RAW))==len(out)
    return out

def build(part,lib):
    target=HERE/f'features_{part}.npy'; stage=target.with_suffix('.partial.npy')
    g=np.load(ROOT/'cache'/f'g_{part}.npy',mmap_mode='r')
    out=np.lib.format.open_memmap(stage,mode='w+',dtype='float32',shape=(len(g),len(NAMES)))
    at=0
    for df in pd.read_csv(ROOT/'data'/f'{part}.csv.gz',dtype=str,usecols=['query','title'],keep_default_na=False,chunksize=60000):
        vals=parse(lib,df['query'],df['title'])
        out[at:at+len(df),:len(RAW)]=vals
        at+=len(df)
        if at%600000==0:print(part,at,flush=True)
    assert at==len(g)
    for i,name in enumerate(RANK):
        out[:,len(RAW)+i]=pd.Series(out[:,RAW.index(name)]).groupby(g,sort=False).rank(method='average',pct=True)
    out.flush();del out
    stage.replace(target)
    print(part,at,'rows done',flush=True)

if __name__=='__main__':
    lib=load_kernel()
    (HERE/'names.json').write_text(json.dumps(NAMES))
    for part in ('train','test'):build(part,lib)
