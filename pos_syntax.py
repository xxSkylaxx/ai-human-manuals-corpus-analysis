"""POS, person and clause analysis. Run with the same Anaconda environment as density_modifiers.py."""
import csv
import re
import math
import random
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path
from hashlib import sha256
import spacy
from density_modifiers import clean,word

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"syntax_results"
OUT.mkdir(exist_ok=True)
POS="NOUN PROPN VERB AUX ADJ ADV ADP DET PRON CCONJ SCONJ PART INTJ X".split()
FIRST=set("i me my mine myself we us our ours ourselves".split())
SECOND=set("you your yours yourself yourselves".split())


def read(name):
    with (ROOT/"density_results"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in r.items()})


def parse():
    nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer"])
    assert (spacy.__version__,nlp.meta["version"])==("3.8.5","3.8.0")
    lines=[]
    for g,check in [("AI","1b384fbd946377f0"),("Human","ab47bd3099ea3556")]:
        p=ROOT/"ai_human_manual_corpora"/(g+" subcorpus.csv")
        assert sha256(p.read_bytes()).hexdigest().startswith(check)
        with p.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                for i,line in enumerate(clean(r["Text"]).splitlines(),1):
                    line=re.sub(r"(?<=[a-z])\.(?=[A-Z][a-z])",". ",line)
                    line=re.sub(r"(?<=[a-z])\.\d+\. +",". ",line)
                    if line.strip():
                        lines.append((r["ID"],i,line))
    rows=[]
    for (key,i,line),doc in zip(lines,nlp.pipe((v[2] for v in lines),batch_size=64)):
        for j,s in enumerate(doc.sents,1):
            words=[t for t in s if word(t)]
            if not words:continue
            root=s.root
            ch=list(root.children)
            sub=next((t for t in ch if t.dep_ in ("nsubj","csubj")),None)
            obj=next((t for t in ch if t.dep_=="dobj"),None)
            passive=any(t.dep_ in ("nsubjpass","auxpass","csubjpass") for t in ch)
            if not re.search(r'[.!]["”’\x27)]*$',s.text.strip()):
                label="Excluded"
            elif passive:label="Passive"
            elif sub is not None and obj is not None and root.pos_=="VERB":
                label="SVO" if sub.i<root.i<obj.i else "OtherOrder"
            elif sub is not None or any(t.dep_=="expl" for t in ch):label="OtherSubject"
            elif root.tag_ in ("VB","VBP") and not any(t.dep_=="aux" and t.tag_=="TO" for t in ch):
                label="Imperative"
            else:label="Unclear"
            rows.append(dict(ID=key,Unit=f"{key}-{i}-{j}",Auto=label,Category=label,
                             S=sub.text if sub is not None else "",Root=root.text,Tag=root.tag_,
                             O=obj.text if obj is not None else "",Pattern=" ".join(t.pos_ for t in words),Text=s.text))
    return rows


def classify(rows):
    # Review decisions reference the zero-based parse export for this fixed corpus.
    assert len(rows)==1860 and rows[402]["Text"].startswith("Select Bézier")
    changes={
        "Imperative":"""42 98 137 180 199 240 258 263 272 281 345 402 408 409 433 438
        650 656 657 746 915 922 932 933 943 973 1034 1042 1051 1064 1069 1193 1357
        1390 1419 1421 1443 1456 1472 1647 1707 1769""",
        "OtherSubject":"""37 475 634 710 732 733 826 848 1758 1797 1856""",
        "SVO":"""248 581 925 1015 1184 1214 1219 1255 1330 1331 1378 1395 1478 1652 1663 1803 1821 1845""",
        "Passive":"1294",
        "Fragment":"""32 33 123 124 334 336 338 339 341 342 344 346 348 349 351 352 354 355 357
        416 417 418 419 420 421 422 423 445 446 447 448 453 455 479 480 481 494 497 504 511 512
        513 514 556 557 558 832 833 958 959 1038 1044 1085 1172 1210 1247 1303 1304 1305 1308
        1309 1312 1315 1335 1337 1339 1352 1367 1372 1394 1399 1401 1411 1412 1455 1475 1481
        1484 1545 1547 1549 1551 1554 1556 1674 1705 1747 1756 1763 1770 1773 1779 1789"""
    }
    for i,r in enumerate(rows):
        r["Row"]=i
        if r["Auto"]=="Unclear":r["Category"]="Imperative" # reviewed residual list, fixed snapshot only
    for cat,items in changes.items():
        for i in map(int,items.split()):
            assert rows[i]["Auto"]!="Excluded"
            rows[i]["Category"]=cat
    for r in rows:
        r["Changed"]=int(r["Category"]!=r["Auto"])
        r["Direct"]=int(r["Category"]=="Imperative" or bool(re.search(r"\b(?:you|your|yourself|yourselves|yours)\b",r["Text"],re.I)))


def agreement(items):
    n=len(items)
    return sum(k*(k-1) for k in Counter(items).values())/(n*(n-1)) if n>1 else None


def analyze(doc,words,units,persons,dist):
    key=doc["ID"]
    n=len(words)
    tags=Counter(t["POS"] for t in words)
    assert n==int(doc["Words"]) and set(tags)<=set(POS)
    row={k:doc[k] for k in ("ID","Pair_ID","Author","Software","Task")}
    row["Words"]=n
    for tag in POS:
        row[tag]=1000*tags[tag]/n
        dist.append(dict(ID=key,POS=tag,Count=tags[tag],Per1000=row[tag]))
    c=Counter()
    for j,t in enumerate(words):
        w=t["Token"].lower()
        if w not in FIRST|SECOND:continue
        if (key,t["Index"]) in [("A013","313"),("H002","137")]:
            role="Label"
        elif w in SECOND:
            role="Reader"
            c["You"]+=w=="you"
            c["Your"]+=w=="your"
        elif key in ("H004","H020") and w in ("i","my"):
            role="ReaderVoice"
        else:role="AuthorOrInclusive"
        c[role]+=1
        persons.append(dict(ID=key,Index=t["Index"],Form=w,Role=role,Dependency=t["Dependency"],
                            WordContext=" ".join(a["Token"] for a in words[max(0,j-8):j+9])))
    c["First"]=c["AuthorOrInclusive"]+c["ReaderVoice"]
    for m in ["You","Your","Reader","First","ReaderVoice","AuthorOrInclusive"]:
        row[m+"_n"]=c[m]
        row[m]=1000*c[m]/n
    clauses=[r for r in units if r["Category"] not in ("Excluded","Fragment")]
    counts=Counter(r["Category"] for r in clauses)
    size=len(clauses)
    row["Units"]=size
    assert size>1 and set(counts)<={"SVO","Passive","OtherSubject","OtherOrder","Imperative"}
    for cat in ("SVO","OtherSubject","Passive","OtherOrder","Imperative"):
        row[cat+"_n"]=counts[cat]
        row[cat]=counts[cat]/size
    dec=size-counts["Imperative"]
    row["Declaratives"]=dec
    row["DeclarativeSVO"]=counts["SVO"]/dec if dec else None
    row["DirectShare"]=mean(r["Direct"] for r in clauses)
    row["AutoSVO"]=sum(r["Auto"]=="SVO" for r in units)/sum(r["Auto"]!="Excluded" for r in units)
    row["ClauseMatch"]=agreement([r["Category"] for r in clauses])
    pats=[r["Pattern"].split() for r in clauses]
    row["Start3Match"]=agreement([tuple(p[:3]) for p in pats if len(p)>=3])
    row["TrigramMatch"]=agreement([tuple(p[i:i+3]) for p in pats for i in range(len(p)-2)])
    for label,flag in [("Imp",True),("Dec",False)]:
        subset=[r["Pattern"].split() for r in clauses if (r["Category"]=="Imperative")==flag]
        row[label+"Start3"]=agreement([tuple(p[:3]) for p in subset if len(p)>=3]) if len(subset)>=5 else None
    return row


def compare(scope,metric,pairs):
    a,h=zip(*[(x[metric],y[metric]) for x,y in pairs if x[metric] is not None and y[metric] is not None])
    dif=[x-y for x,y in zip(a,h)]
    u,v=sum(t>0 for t in dif),sum(t<0 for t in dif)
    r=dict(Scope=scope,Metric=metric,N=len(dif),AI=mean(a),Human=mean(h),Delta=mean(dif),
           AI_higher=u,Tie=len(dif)-u-v,Human_higher=v,Low="",High="",Sign_p="")
    if scope=="All":
        rng=random.Random(2026)
        b=sorted(sum(rng.choices(dif,k=len(dif)))/len(dif) for _ in range(20000))
        p=min(1,2*sum(math.comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        r.update(Low=b[499],High=b[19499],Sign_p=p)
    return r


def main():
    units=parse()
    classify(units)
    save("sentences",units)
    tokens=read("tokens")
    persons,dist,results=[],[],[]
    grouped=defaultdict(dict)
    for d in read("documents"):
        k=d["ID"]
        row=analyze(d,[r for r in tokens if r["ID"]==k],[r for r in units if r["ID"]==k],persons,dist)
        results.append(row)
        grouped[row["Pair_ID"]][row["Author"]]=row
    assert len(grouped)==20
    save("pronouns",persons)
    save("pos",dist)
    save("documents",results)
    metrics=POS+["You","Your","Reader","First","AuthorOrInclusive","ReaderVoice","SVO","DeclarativeSVO",
                "Imperative","Passive","OtherSubject","ClauseMatch","Start3Match","TrigramMatch","AutoSVO",
                "DirectShare","ImpStart3","DecStart3"]
    differences=[]
    scopes=defaultdict(list)
    for pid,g in sorted(grouped.items()):
        a,h=g["AI"],g["Human"]
        assert all(a[k]==h[k] for k in ("Task","Software"))
        scopes["All"].append((a,h))
        scopes[a["Task"]].append((a,h))
        differences.append(dict(Pair_ID=pid,Task=a["Task"],Software=a["Software"],
            **{k:a[k]-h[k] if a[k] is not None and h[k] is not None else None for k in metrics}))
    save("pairs",differences)
    summary=[compare(scope,m,pairs) for scope,pairs in scopes.items() for m in metrics
             if any(a[m] is not None and h[m] is not None for a,h in pairs)]
    summary.append(compare("AtLeast5Dec","DeclarativeSVO",[(a,h) for a,h in scopes["All"]
                          if min(a["Declaratives"],h["Declaratives"])>=5]))
    save("summary",summary)


if __name__=="__main__":
    main()
