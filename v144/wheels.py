"""Read automotive wheel sizes as physical fields, not as a bag of model numbers."""
from functools import lru_cache
import re
import unicodedata

LOOK=str.maketrans({'р':'r','х':'x','×':'x','*':'x','ё':'е',',':'.'})
TYRE=re.compile(r'(?<!\d)([123]\d[05])\s*[/ x.\-]\s*([2-9][05]|82)(?!\d)(?:[ /x.\-]*(?:z?r\s*)?(1[2-9]|2[0-4])(?!\d))?')
RIM=re.compile(r'(?<![a-zа-я])z?r\s*[- ]?(1[2-9]|2[0-4])(?!\d)')
WHEEL=re.compile(r'(?<![\d.])([4-9]|1[0-3])(?:\.(0|5))?\s*j?\s*x\s*r?\s*(1[2-9]|2[0-4])(?!\d)')
PCD=re.compile(r'(?<![\d.])([3-8])\s*x\s*(9\d|1\d\d|20[0-5])(?:\.(\d))?(?!\d)')
CONTEXT=re.compile(r'\b(?:шин[а-я]*|покрыш[а-я]*|резин[а-я]*|колес[а-я]*|диск[а-я]*|липучк[а-я]*|зимн[а-я]*|летн[а-я]*)\b')
ONLY=re.compile(r'\s*r\s*[- ]?(1[2-9]|2[0-4])(?:с|c)?\s*')
def parse(text,query=False):
    clean=unicodedata.normalize('NFKC',text).casefold()
    s=clean.translate(LOOK)
    values={}
    def put(k,x):values.setdefault(k,set()).add(int(x))
    for match in TYRE.finditer(s):
        width,ratio,rim=match.groups()
        if 115<=int(width)<=355 and 25<=int(ratio)<=95:
            put('width',width)
            put('ratio',ratio)
            if rim:put('rim',rim)
    for m in WHEEL.finditer(s):
        put('j10',10*int(m[1])+int(m[2] or '0'))
        put('rim',m[3])
    for m in PCD.finditer(s):
        put('holes',m[1])
        put('pcd10',10*int(m[2])+int(m[3] or '0'))
    if query and not values and not CONTEXT.search(clean.replace('ё','е')) and not ONLY.fullmatch(s):
        return {}
    for m in RIM.finditer(s):put('rim',m[1])
    return values

@lru_cache(maxsize=20000)
def request(text):
    if not re.search(r'\d',text):return {}
    fields=parse(text,True)
    if any(len(v)>1 for v in fields.values()):return {}
    return {k:next(iter(v)) for k,v in fields.items()}

def classify(q,title):
    if not q:return 0
    t=parse(title)
    if any(len(t[k])>1 for k in q if k in t):return 0
    if any(x not in t[k] for k,x in q.items() if k in t):return -1
    return int(all(k in t for k in q))

def check():
    cases=[
        ('205 65 16с','205/65 R16C 107T',1),('205/65 R16','205/55R16C',-1),
        ('205 65 16','шина R16',0),('зимняя резина р 16','Bridgestone 185/65R15',-1),
        ('диски 7,5×R17 5×108','Литые диски 7.5Jx17 5x108',1),
        ('диски 7,5×R17 5×108','Литые диски 7×R17 5×108',-1),
        ('колеса 5*114,3','Диск 5х114.3',1),('диски 4х100','5×100',-1),
        ('диски r15 r16','диск r16',0),('r16','подходят R15 и R16',0),
        ('bmw r1200','R16',0),('Audi A4','Дверь 2005',0),
        ('зимняя резина r 14','не указано',0),('резина 195/65r15','195 65 15',1)]
    for q,t,v in cases:assert classify(request(q),t)==v,(q,t,request(q),parse(t))
    return len(cases)

if __name__=='__main__':print(check())
