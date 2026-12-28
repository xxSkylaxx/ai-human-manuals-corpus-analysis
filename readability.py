from pathlib import Path
import random, csv, re, math
from statistics import mean, stdev
from collections import Counter,defaultdict

root=Path(__file__).resolve().parent
out=root/'readability_results'
out.mkdir(exist_ok=True)

def read(p):
    with (root/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

cmu={}
for line in (root/'.readability_lib/cmudict/data/cmudict.dict').read_text(encoding='utf-8').splitlines():
    key,*phones=line.split('#')[0].split()
    cmu.setdefault(key,sum(p[-1].isdigit() for p in phones))
sent=read('voice_results/sentences.csv')
assert [int(s['Number']) for s in sent]==list(range(1,1336))
meta=[r for r in read('sentence_length_results/documents.csv') if r['Scope']=='Reviewed']
def words(s):return re.findall("[A-Za-z]+(?:'[A-Za-z]+)*",s.replace("’","'"))

special=dict(zotero=3,midi=2,ctrl=2,gimp=1,reaper=2,vs=2,ok=2,inkscape=2,webcam=2,
    quantization=4,viewport=2,executable=5,obs=3,splines=1,asio=4,macos=3,ai=2,
    wasapi=3,spline=1,overdub=3,cmd=2,png=3,pc=2,nurbs=1,gitignore=3,gif=1,
    mme=3,resize=2,usb=3,fx=2,hsl=3,reproducible=5,tarball=2,vst=3,gpu=3,url=3,
    metronome=3,quantize=2,esc=2,copilot=3,hdris=4,resized=2,sqlite=3,
    reinstallation=5,exe=3,dmg=3,chromebook=2,vsti=4,apis=3,untracked=2,jpeg=2)
def count(t):
    k=t.lower()
    base=k.removesuffix("'s")
    if base in special:return special[base],'Custom'
    if cmu.get(k):return cmu[k],'CMU'
    if t.isupper() and len(t)<=4:return len(t)+2*t.count('W'),'Spelled'
    k=base.replace("'","")
    n=len(re.findall('[aeiouy]+',k))
    if k.endswith('e') and not re.search('[^aeiouy]le$',k):n-=1
    return max(n,1),'Estimate'

tokens=defaultdict(list)
for s in sent:
    tokens[s['ID']]+=words(s['Text'])
freq={g:Counter(t for d in meta if d['Author']==g for t in tokens[d['ID']]) for g in ('AI','Human')}
forms=freq['AI']+freq['Human']
lookup={t:count(t) for t in forms}
save('words',[dict(Form=t,AI=freq['AI'][t],Human=freq['Human'][t],Syllables=lookup[t][0],Method=lookup[t][1]) for t in forms])
docs=[]
for d in meta:
    ts=tokens[d['ID']]
    n=len(ts)
    s=int(d['Sentences'])
    assert s==sum(x['ID']==d['ID'] for x in sent)
    l=sum(sum(c.isalpha() for c in t) for t in ts)
    y=sum(lookup[t][0] for t in ts)
    alt=sum(len(t)+2*t.count('W') if t.isupper() and 2<=len(t)<=6 else lookup[t][0] for t in ts)
    a,b,c=n/s,y/n,l/n
    docs.append(dict({k:d[k] for k in ['ID','Pair_ID','Software','Task','Author']},Sentences=s,Words=n,
        Letters=l,Syllables=y,ASL=a,ASW=b,LettersPerWord=c,FRE=206.835-1.015*a-84.6*b,
        FKGL=.39*a+11.8*b-15.59,CLI=5.88*c-29.6/a-15.8,
        FRE_spell=206.835-1.015*a-84.6*alt/n,FKGL_spell=.39*a+11.8*alt/n-15.59))
save('documents',docs)
pairs=[]
for p in sorted(set(d['Pair_ID'] for d in docs)):
    x,h=sorted([d for d in docs if d['Pair_ID']==p],key=lambda d:d['Author'])
    assert x['Author']=='AI' and h['Author']=='Human' and x['Task']==h['Task']
    pairs.append((x,h))
assert len(pairs)==20
metrics=['FRE','FKGL','CLI','ASL','ASW','LettersPerWord','FRE_spell','FKGL_spell']
diffs=[]
for x,h in pairs:
    delta={m:x[m]-h[m] for m in metrics}
    diffs.append(dict(Pair=x['Pair_ID'],Task=x['Task'],Software=x['Software'],**delta,
        FRE_length=-1.015*delta['ASL'],FRE_syllables=-84.6*delta['ASW'],
        FKGL_length=.39*delta['ASL'],FKGL_syllables=11.8*delta['ASW']))
save('pairs',diffs)
summary=[]
for scope in ['All','Without_REAPER',*dict.fromkeys(x['Task'] for x,h in pairs)]:
    sub=[(x,h) for x,h in pairs if scope in ('All',x['Task']) or (scope=='Without_REAPER' and x['Software'].lower()!='reaper')]
    for m in metrics:
        a,b=zip(*[(x[m],h[m]) for x,h in sub])
        ds=[u-v for u,v in zip(a,b)]
        u,v=sum(d>1e-10 for d in ds),sum(d< -1e-10 for d in ds)
        n=len(ds)
        stats={}
        if n>5:
            rng=random.Random(2026)
            boot=sorted(sum(rng.choices(ds,k=n))/n for _ in range(20000))
            p=min(1,2*sum(math.comb(u+v,j) for j in range(min(u,v)+1))/2**(u+v))
            stats=dict(Low=boot[499],High=boot[19499],dz=mean(ds)/stdev(ds),Sign_p=p)
        summary.append(dict(Scope=scope,Metric=m,N=n,AI=mean(a),Human=mean(b),Delta=mean(ds),AI_higher=u,Ties=n-u-v,Human_higher=v,**stats))
        if (scope=='All' or m in metrics[:3]): print(scope,m,*[round(val,5) for val in list(summary[-1].values())[3:]])
save('summary',summary)
for g,c in freq.items():print(g,sum(c.values()),Counter({k:sum(v for t,v in c.items() if lookup[t][1]==k) for k in ('CMU','Custom','Estimate','Spelled')}))
for k in list(diffs[0])[-4:]:print(k,mean(d[k] for d in diffs))

