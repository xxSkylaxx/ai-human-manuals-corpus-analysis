"""Run with Anaconda Python and the same spaCy pipeline as density_modifiers.py."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import random
from math import comb
from statistics import mean
import spacy
from density_modifiers import clean,word

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"phrasal_results"
OUT.mkdir(exist_ok=True)
GROUPS=("AI","Human")
# Reviewed token locations. Each included item counts once, including separated particles.
ACCEPT={
    "set up":"A006:1 A010:888 H001:220 H004:454 H006:61 H006:81 H008:1 H008:8 H010:23 H012:22 H013:168 H013:185 H013:192 H014:147",
    "sign in":"A013:67 A019:414 H016:238",
    "hold down":"A014:80 H014:106",
    "back up":"A018:1 A018:8 A018:53 H018:1 H018:13 H018:99 H018:114 H018:164 H018:221",
    "turn on":"H008:158 H012:115",
    "watch out":"H009:172",
    "try out":"H010:236",
    "show up":"H010:371",
    "make up (of)":"H011:87",
    "cancel out":"H011:500",
    "switch on":"H012:276",
    "play back":"H012:494",
    "fade out":"H015:187",
    "turn off":"H016:1429",
    "track down":"H019:291 H019:522",
    "fill in":"H019:306 H019:537",
}
REJECT={
    "Compound noun: add-on":"A007:409",
    "Compound modifier: drop-down":"A009:52 A009:67 A010:190 A010:238 A010:349 A015:220",
    "Noun or attributive noun: plug-in":"A012:88 A012:381",
    "Literal direction: scroll down":"A014:161",
    "Literal direction: move up":"A018:243",
    "Quantity: up to":"H008:206",
    "Language code: en":"H009:103",
    "Spatial preposition: over your game":"H010:318",
    "Compound modifier: built-in":"H013:1471",
    "Compound modifier: sign-in":"H016:1315",
    "Compound modifier: run-on":"H019:265 H019:478",
}
# Additional candidates identified in a concordance review, not part of prt precision.
EXTRA={
    "A014:42":("log in","Account authentication"),
    "H012:653":("play back","Reproduce recorded audio"),
    "H017:218":("play back","Reproduce recorded audio"),
    "H013:1942":("lock out (of)","Prevent access, separated particle"),
}
EDGE={"H007:200":("switch back","Return to earlier settings, directional reading possible"),
      "H012:187":("work round","Also analyzable as prepositional, joined text follows")}
TITLES=set("A006:1 A010:888 A018:1 A018:53 H008:1 H012:494 H018:1".split())
REPEATS={"H019:522","H019:537"}
METRICS=["Raw","Validated","Directional","Supplemented","Broad","NoHeadHits","NoRepeatHits","NoSetup","NoBackup","Per100Verbs","HasPV"]


def save(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in r.items()})


def compare(pairs,scope,metric):
    a,h=zip(*[(p[0][metric],p[1][metric]) for p in pairs])
    d=[x-y for x,y in zip(a,h)]
    u,v=sum(t>0 for t in d),sum(t<0 for t in d)
    r=dict(Scope=scope,Metric=metric,N=len(d),AI=mean(a),Human=mean(h),AI_minus_Human=mean(d),
           AI_higher=u,Tie=len(d)-u-v,Human_higher=v,Low="",High="",Sign_p="")
    if scope=="All":
        rng=random.Random(2026)
        b=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(20000))
        p=min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        r.update(Low=b[499],High=b[19499],Sign_p=p)
    return r


def main():
    nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer"])
    if (spacy.__version__,nlp.meta["version"])!=("3.8.5","3.8.0"):
        raise ValueError("Recheck the token-level coding before changing the pipeline.")
    approved={i:k for k,ids in ACCEPT.items() for i in ids.split()}
    rejected={i:k for k,ids in REJECT.items() for i in ids.split()}
    assert not approved.keys() & rejected.keys()
    data=[]
    for g,digest in zip(GROUPS,["1b384fbd946377f0","ab47bd3099ea3556"]):
        path=ROOT/"ai_human_manual_corpora"/(g+" subcorpus.csv")
        if not sha256(path.read_bytes()).hexdigest().startswith(digest):
            raise ValueError("Source changed. Repeat contextual validation.")
        with path.open(encoding="utf-8-sig",newline="") as f:
            data.extend(csv.DictReader(f))
    log,docs,seen=[],[],set()
    for r,doc in zip(data,nlp.pipe([clean(v["Text"]) for v in data],batch_size=4)):
        r.pop("Text")
        words=[t for t in doc if word(t)]
        n=len(words)
        verbs=sum(t.pos_=="VERB" for t in words)
        c=Counter()
        for t in doc:
            loc=f"{r['ID']}:{t.i}"
            if t.dep_=="prt":
                c["Raw"]+=1
                if loc in approved:
                    decision,form,note="Include",approved[loc],"Verbal particle in context"
                    c["Validated"]+=1
                    c["NoHeadHits"]+=loc not in TITLES
                    c["NoRepeatHits"]+=loc not in REPEATS
                    c["NoSetup"]+=form!="set up"
                    c["NoBackup"]+=form!="back up"
                else:
                    decision,form,note="Exclude","",rejected[loc]
                    c["Literal"]+=note.startswith("Literal")
            elif loc in EXTRA or loc in EDGE:
                decision="Supplement" if loc in EXTRA else "Borderline"
                form,note=(EXTRA if loc in EXTRA else EDGE)[loc]
                c[decision]+=1
            else:continue
            seen.add(loc)
            log.append(dict(**r,Location=loc,Token=t.text,Dependency=t.dep_,Head=t.head.text,
                       HeadPOS=t.head.pos_,Decision=decision,Form=form,Note=note,
                       Heading=int(loc in TITLES),RepeatedPassage=int(loc in REPEATS),
                       Context=" ".join(doc.text[max(0,t.idx-80):t.idx+len(t)+95].split())))
        c["Directional"]=c["Validated"]+c["Literal"]
        c["Supplemented"]=c["Validated"]+c["Supplement"]
        c["Broad"]=c["Supplemented"]+c["Literal"]+c["Borderline"]
        row=dict(**r,Words=n,Verbs=verbs,Per100Verbs=100*c["Validated"]/verbs,HasPV=int(c["Validated"]>0))
        for k in METRICS[:-2]:
            row[k+"_n"]=c[k]
            row[k]=1000*c[k]/n
        docs.append(row)
    assert seen==set(approved)|set(rejected)|set(EXTRA)|set(EDGE)
    assert sum(d["Words"] for d in docs)==19536 and len(docs)==40
    paired=defaultdict(dict)
    for d in docs:paired[d["Pair_ID"]][d["Author"]]=d
    scopes=defaultdict(list)
    diffs=[]
    for pid,group in sorted(paired.items()):
        a,h=[group[g] for g in GROUPS]
        assert all(a[k]==h[k] for k in ("Software","Task"))
        scopes["All"].append((a,h))
        scopes[a["Task"]].append((a,h))
        diffs.append(dict(Pair_ID=pid,Software=a["Software"],Task=a["Task"],AI_n=a["Validated_n"],
                          Human_n=h["Validated_n"],AI_rate=a["Validated"],Human_rate=h["Validated"],
                          **{k+"_delta":a[k]-h[k] for k in METRICS}))
    assert len(diffs)==20
    summary=[compare(pairs,scope,k) for scope,pairs in scopes.items() for k in METRICS]
    pooled=[]
    for g in GROUPS:
        rows=[d for d in docs if d["Author"]==g]
        n=sum(d["Words"] for d in rows)
        x=dict(Author=g,Words=n,Documents_with_PV=sum(d["HasPV"] for d in rows))
        for k in METRICS[:-2]:
            x[k+"_n"]=sum(d[k+"_n"] for d in rows)
            x[k]=1000*x[k+"_n"]/n
        pooled.append(x)
    types=[]
    for form in sorted(ACCEPT):
        x=dict(Form=form)
        for g in GROUPS:
            ids=[t["ID"] for t in log if t["Decision"]=="Include" and t["Author"]==g and t["Form"]==form]
            x[g]=len(ids)
            x[g+"_docs"]=len(set(ids))
        types.append(x)
    for name,table in [("validation",log),("documents",docs),("pairs",diffs),("summary",summary),
                       ("pooled",pooled),("forms",types)]:
        save(name,table)


if __name__=="__main__":
    main()
