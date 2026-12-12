"""Distinguish a workshop fee or a dismantled donor from a complete product in the same slate."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v157/workshop'
NORMAL,SERVICE,DONOR,UNCLEAR=range(4)


def expr(rx):
    return re.compile(r'(?<!\w)(?:'+rx+r')(?!\w)')


# Reserve the extensive parser for a small fraction of all titles.
HINT=re.compile('ремонт|монтаж|смонт|установ|сбор|соберу|прошь|настро|перетяж|прошив|покрас|диагност|реставр|замен|почин|обслуж|услуг|разбор|разбир|запчаст|частям|восстан|неиспр|нерабоч|не раб|не включ|донор|слом|требует',re.I)
# A buyer may explicitly seek a repair, spare or non-working unit. In that case
# interpret neither class as a conflict, even if it is rare in the slate.
ASK=expr(r'ремонт\w*|отремонт\w*|почин\w*|услуг\w*|мастер\w*|наладк\w*|монтаж\w*|установ\w*|'
         r'сборк\w*|собрать|диагност\w*|замен\w*|прошив\w*|настро\w*|реставр\w*|покрас\w*|'
         r'обслуж\w*|перетяж\w*|разбор\w*|авторазбор\w*|разбир\w*|запчаст\w*|донор\w*|'
         r'на детали|по частям|восстанов\w*|слом\w*|битый|битая|дефект\w*|неисправ\w*|'
         r'не\s*(?:работ\w*|включ\w*|рабоч\w*)')
DAMAGED=expr(r'(?:под|в|на) ремонт|нужен ремонт|требу(?:ет|ется) ремонт[а]?|'
             r'(?:на|под) восстановление|на (?:запчасти|зап части|детали)|по запчастям|'
             r'разбор(?:ка|е|ку)?|авторазбор(?:ка)?|разбираю|донор(?:ом)?|не\s*работа(?:ет|ют)|'
             r'не\s*включа(?:ется|ются)|не\s*рабоч(?:ий|ая|ее|ие)|неисправ(?:ен|на|но|ны|ный|ная|ное|ные)|'
             r'слом(?:ан|ана|ано|аны|анный|анная|анные|анное)')
SERVICE_ACTION=expr(r'ремонт(?:ирую|ируем)?|обслуживание|диагностика|реставрация|перетяжка|'
                    r'покраска|настройка|монтаж|замена|установка|прошивка|сборка')
LEAD=re.compile(r'^(?:срочный |выездной |качественный |профессиональный |мастер |услуги? (?:по )?)?'
                r'(?:ремонт(?:ирую|ируем)?|обслуживание|диагностика|реставрация|перетяжка|'
                r'покраска|настройка|монтаж|замена|установка|прошивка|сборка)\b')
CLEAR_ACTION=expr(r'ремонтирую|ремонтируем|отремонтирую|починю|установлю|смонтирую|соберу|'
                  r'настрою|прошьем|услуги? (?:по )?(?:ремонт\w*|монтаж\w*|сборк\w*|установк\w*)')
# Guard a sale with included service and technical names such as drum kits.
PROTECT=expr(r'без ремонта|не ремонт|после ремонта|ремкомплект|набор|комплект для|'
             r'продам|продажа|продаю|продается|выкуп|обмен|с установкой|с монтажом|'
             r'сборка (?:пк|компьютер\w*|игров\w*|системн\w*)|'
             r'установка (?:ударн\w*|барабан\w*|буров\w*|холодильн\w*|насосн\w*|'
             r'кранов\w*|самосвальн\w*|пожарн\w*|пескоструйн\w*|стоматолог\w*)')
STRIP=re.compile(r'[^а-яa-z0-9]+')


def norm(t):
    return STRIP.sub(' ',t.casefold().replace('ё','е')).strip()


@lru_cache(75000)
def request(q):
    return bool(ASK.search(norm(q)))


def classify(t):
    if not HINT.search(t):return NORMAL
    text=norm(t)
    if DAMAGED.search(text):
        return DONOR
    if PROTECT.search(text):return NORMAL
    if CLEAR_ACTION.search(text) or LEAD.search(text):return SERVICE
    return UNCLEAR if SERVICE_ACTION.search(text) else NORMAL


def check():
    cases=[('Ремонт компрессора',SERVICE),('Компрессор под ремонт',DONOR),
           ('Компрессор без ремонта',NORMAL),('Ремонт и продажа ноутбуков',NORMAL),
           ('Смартфон не включается',DONOR),('Требует ремонта',DONOR),('В разбор BMW X5',DONOR),
           ('Sony PS5 на запчасти',DONOR),('Установка ударная',NORMAL),
           ('Сборка ПК под ключ',NORMAL),('С монтажом',NORMAL),
           ('Насос после ремонта',NORMAL),('Ремкомплект тормозной системы',NORMAL),
           ('Гарнитурная кухня, сборка',UNCLEAR),('Реставрация кресла',SERVICE)]
    for t,label in cases:assert classify(t)==label,(t,label)
    assert request('ноутбук на запчасти') and request('замена масла') and not request('ноутбук asus')


def prepare(part):
    check()
    total=len(np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r'))
    data=np.zeros(total,np.uint8)
    offset=0
    for x in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','title'],keep_default_na=False,chunksize=100000):
        idx,terms=pd.factorize(x['query'])
        ask=np.fromiter(map(request,terms),np.uint8)[idx]
        roles=np.fromiter(map(classify,x.title),np.uint8,count=len(x))
        data[offset:offset+len(x)]=roles+4*ask
        offset+=len(x)
    assert offset==total
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/f'{part}.npy',data)
    print(part,np.bincount(data,minlength=8),flush=True)


if __name__=='__main__':
    for split in ('train','test'):prepare(split)
