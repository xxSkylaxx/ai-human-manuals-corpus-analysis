"""spaCy negation audit. Run with the Anaconda environment used for density_modifiers.py."""
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
from math import comb
from statistics import mean
import csv
import random
import re
import spacy
from density_modifiers import clean,word

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"negation_results"
OUT.mkdir(exist_ok=True)
MARKERS=set("not n't no never none neither nor nobody nothing nowhere cannot".split())
WIDE={"without","unless"}
RX=re.compile(r"\b(?:no|not|never|none|neither|nor|nobody|nothing|nowhere|cannot)\b|n't\b",re.I)
# Context decisions refer to the fixed full-document token indices.
EXCLUDE={
    "A015:388":"None is a gradient option",
    "A016:2":"Git Not Found error title",
    "H002:245":"No button followed by joined list number",
    "H013:2191":"never is a configuration value",
    "H016:47":"Git not found error heading",
    "H016:56":"Quoted Git not found message",
    "H016:97":"not only expands scope rather than denying the action",
}
ROLES={
    "Condition":"""A004:179 A005:125 A006:199 A006:226 A006:252 A007:517 A007:583 A013:258
        A015:227 A016:13 A016:48 A020:368 A020:529 H001:27 H004:303 H004:375 H004:556 H010:71
        H012:293 H013:337 H013:357 H013:1605 H016:41 H016:108 H016:130 H016:475 H016:592
        H016:1368 H016:1423 H016:1529 H016:2051""",
    "NegativeDirective":"H005:137 H013:1873 H016:885 H018:341",
    "Contrast":"H013:1936 H015:426 H016:618 H016:1071 H017:220",
    "OptionExplanation":"H013:2193",
    "Description":"""A002:375 A008:170 A009:113 A010:108 A011:644 A012:340 A013:362 A015:392
        A020:156 A020:476 H001:150 H001:158 H001:171 H001:417 H003:37 H003:129 H005:39 H005:92
        H007:255 H007:276 H010:136 H010:152 H010:502 H011:143 H011:573 H012:679 H013:128 H013:1424
        H013:1477 H013:1618 H013:1786 H016:62 H016:226 H016:245 H016:348 H016:376 H016:542
        H016:563 H016:780 H016:1015 H016:1059 H016:1165 H016:1185 H016:1233 H016:1251 H016:1259
        H016:1274 H016:1440 H016:1480 H016:1551 H016:1661 H016:1670 H016:1682 H017:180 H017:241
        H017:247 H018:42 H018:261 H018:267 H018:369 H019:100 H019:282 H019:395 H019:513
        H020:49 H020:159"""
}
ROLE={loc:role for role,ids in ROLES.items() for loc in ids.split()}
METRICS=["RawNeg","ValidatedNeg","Core","NotFamily","Expanded","Condition","NegativeDirective",
         "Description","Contrast","OptionExplanation","NoConditions","NoHeadHits","NoRepeatHits"]


def save(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in row.items()})


def compare(scope,pairs,metric):
    x,y=zip(*[(a[metric],h[metric]) for a,h in pairs])
    d=[a-b for a,b in zip(x,y)]
    u,v=sum(t>0 for t in d),sum(t<0 for t in d)
    r=dict(Scope=scope,Metric=metric,N=len(d),AI=mean(x),Human=mean(y),Delta=mean(d),
           AI_higher=u,Tied=len(d)-u-v,Human_higher=v,Low="",High="",Sign_p="")
    if len(d)>5:
        rng=random.Random(2026)
        b=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(20000))
        p=min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        r.update(Low=b[499],High=b[19499],Sign_p=p)
    return r


def get_marker(t,doc):
    w=t.lower_
    if w=="no.8":return "no"
    if w=="not" and t.i and doc[t.i-1].lower_=="can" and not doc[t.i-1].whitespace_:return "cannot"
    if w=="no" and t.i+1<len(doc) and doc[t.i+1].lower_=="longer":return "no longer"
    return w


def audit(d,doc):
    key=d["ID"]
    hits=[]
    for t in doc:
        if t.dep_!="neg" and t.lower_ not in MARKERS|WIDE|{"no.8"}:continue
        loc=f"{key}:{t.i}"
        form=get_marker(t,doc)
        if loc in EXCLUDE:role="Exclude"
        elif form in WIDE:role="Extended"
        else:role=ROLE[loc]
        core=int(role in ROLES)
        hits.append(dict(ID=key,Location=loc,Token=t.text,Marker=form,Dependency=t.dep_,Head=t.head.text,
                    RawNeg=int(t.dep_=="neg"),Core=core,Role=role,Reason=EXCLUDE.get(loc,""),
                    Context=" ".join(doc.text[max(0,t.idx-78):t.idx+len(t)+90].split())))
    return hits


def main():
    nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer"])
    assert (spacy.__version__,nlp.meta["version"])==("3.8.5","3.8.0")
    data=[]
    for group,digest in [("AI","1b384fbd946377f0"),("Human","ab47bd3099ea3556")]:
        path=ROOT/"ai_human_manual_corpora"/(group+" subcorpus.csv")
        if not sha256(path.read_bytes()).hexdigest().startswith(digest):
            raise ValueError("Recheck context coding for revised input.")
        with path.open(encoding="utf-8-sig",newline="") as f:
            data.extend(csv.DictReader(f))
    # Map reviewed markers, in order, to the prior reviewed sentence sample.
    sent=defaultdict(list)
    with (ROOT/"syntax_results"/"sentences.csv").open(encoding="utf-8-sig",newline="") as f:
        for s in csv.DictReader(f):sent[s["ID"]].append(s)
    validations,docs,sentlog=[],[],[]
    for d,doc in zip(data,nlp.pipe([clean(r["Text"]) for r in data],batch_size=4)):
        d.pop("Text")
        hits=audit(d,doc)
        validations.extend(hits)
        short=[r for r in hits if r["Role"]!="Extended"]
        cursor=units=negative=0
        for s in sent[d["ID"]]:
            matches=list(RX.finditer(s["Text"]))
            group=short[cursor:cursor+len(matches)]
            cursor+=len(matches)
            assert len(group)==len(matches)
            for hit,m in zip(group,matches):
                assert hit["Marker"].split()[0]==m.group().lower(), (hit,m.group())
                hit["Unit"]=s["Unit"]
            if s["Category"] in ("Fragment","Excluded"):continue
            units+=1
            count=sum(h["Core"] for h in group)
            negative+=int(count>0)
            sentlog.append(dict(ID=d["ID"],Unit=s["Unit"],Category=s["Category"],CoreCount=count,Text=s["Text"]))
        assert cursor==len(short),(d["ID"],cursor,len(short))
        for hit in hits:hit.setdefault("Unit","")
        n=sum(word(t) for t in doc)
        c=Counter()
        for r in hits:
            c["RawNeg"]+=r["RawNeg"]
            c["Expanded"]+=r["Core"] or r["Role"]=="Extended"
            if not r["Core"]:continue
            c["ValidatedNeg"]+=r["RawNeg"]
            c["Core"]+=1
            c[r["Role"]]+=1
            c["NotFamily"]+=r["Marker"] in ("not","n't","cannot")
            c["NoConditions"]+=r["Role"]!="Condition"
            c["NoHeadHits"]+=r["Location"] not in {"H016:1251","H016:1670"}
            c["NoRepeatHits"]+=r["Location"]!="H019:513"
        row=dict(**d,Words=n,Sentences=units,NegativeSentences=negative,SentenceShare=negative/units)
        for m in METRICS:
            row[m+"_n"]=c[m]
            row[m]=1000*c[m]/n
        docs.append(row)
    assert {h["Location"] for h in validations if h["Role"]!="Extended"}==set(ROLE)|set(EXCLUDE)
    assert sum(r["Words"] for r in docs)==19536 and len(sentlog)==1317
    pairs=defaultdict(dict)
    for d in docs:pairs[d["Pair_ID"]][d["Author"]]=d
    scopes=defaultdict(list)
    differences=[]
    for pid,g in sorted(pairs.items()):
        a,h=g["AI"],g["Human"]
        assert all(a[k]==h[k] for k in ("Task","Software"))
        for scope in ["All",a["Task"]]+(["Without_P016"] if pid!="P016" else []):
            scopes[scope].append((a,h))
        if a["Task"]!="Troubleshooting":
            scopes["Without_troubleshooting"].append((a,h))
        differences.append(dict(Pair_ID=pid,Software=a["Software"],Task=a["Task"],
            AI_count=a["Core_n"],Human_count=h["Core_n"],AI_rate=a["Core"],Human_rate=h["Core"],
            **{k+"_delta":a[k]-h[k] for k in METRICS+["SentenceShare"]}))
    assert len(differences)==20
    summary=[compare(scope,p,k) for scope,p in scopes.items() for k in METRICS+["SentenceShare"]]
    pooled=[]
    for author in ("AI","Human"):
        subset=[r for r in docs if r["Author"]==author]
        p=dict(Author=author,DocumentsWithNeg=sum(r["Core_n"]>0 for r in subset))
        for k in ["Words","Sentences","NegativeSentences"]+[k+"_n" for k in METRICS]:
            p[k]=sum(r[k] for r in subset)
        p["Core_per1000"]=1000*p["Core_n"]/p["Words"]
        pooled.append(p)
    markers=[]
    for m in sorted({h["Marker"] for h in validations}):
        row=dict(Marker=m)
        for g in ("AI","Human"):
            relevant=[h for h in validations if h["ID"][0]==g[0] and h["Marker"]==m]
            for k in ["RawNeg","Core"]:row[g+"_"+k]=sum(h[k] for h in relevant)
            row[g+"_extended_only"]=sum(h["Role"]=="Extended" for h in relevant)
        markers.append(row)
    for name,rows in [("validation",validations),("sentences",sentlog),("documents",docs),
                      ("summary",summary),("pairs",differences),("pooled",pooled),("markers",markers)]:
        save(name,rows)


if __name__=="__main__":
    main()
