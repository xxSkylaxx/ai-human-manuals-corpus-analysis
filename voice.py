"""Voice audit on the reviewed sentence-length sample, spaCy 3.8.5."""
from pathlib import Path
import csv
from collections import Counter,defaultdict
from statistics import mean
from math import comb
import random
import hashlib
import spacy

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"voice_results"
OUT.mkdir(exist_ok=True)
SOURCE=ROOT/"sentence_length_results"/"sentences.csv"
LABELS={"nsubjpass","auxpass","csubjpass"}


def save(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in r.items()})


def parse():
    if not hashlib.sha256(SOURCE.read_bytes()).hexdigest().startswith("7b3f981f2eabe58a"):
        raise ValueError("Sentence data changed. Recheck the review indices before reuse.")
    nlp=spacy.load("en_core_web_sm",disable=["ner"])
    assert (spacy.__version__,nlp.meta["version"])==("3.8.5","3.8.0")
    with SOURCE.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    hits=[]
    for i,(r,d) in enumerate(zip(rows,nlp.pipe([s["Text"] for s in rows],batch_size=32)),1):
        root=next(t for t in d if t.dep_=="ROOT")
        by_head=defaultdict(list)
        for t in d:
            if t.dep_ in LABELS:by_head[t.head.i].append(t)
        for j,children in by_head.items():
            hits.append(dict(Number=i,ID=r["ID"],HeadIndex=j,Head=d[j].text,Relation=d[j].dep_,
                             Labels=" ".join(t.dep_ for t in children),Tokens=" ".join(t.text for t in children),
                             Text=r["Text"]))
        r.update(Number=i,Root=root.text,Tag=root.tag_,POS=root.pos_,Lemma=root.lemma_,
                 RootPassive=int(root.i in by_head),AnyPassive=int(bool(by_head)),
                 Predicates=len(by_head),Roots=sum(t.dep_=="ROOT" for t in d))
    save("dependencies",hits)
    return rows,hits


# First main predicate, following the same order as the reviewed sentence sample.
REVIEW={
    59:("Active","Imperative","Main command click after once-clause"),
    228:("Active","Imperative","Passive conditional, main command create"),
    745:("Other","Declarative","First complement missing, later quarantined may be passive"),
    773:("Other","Declarative","Existential there are"),
    788:("Other","Declarative","Existential there are"),
    798:("Passive","Declarative","Joined beasked represents be asked"),
    822:("Other","Imperative","Be sure is copular"),
    868:("Other","Declarative","First clause existential, later instruction"),
    879:("Passive","Declarative","First main predicate are saved"),
    889:("Passive","Declarative","First main predicate are highlighted"),
    898:("Passive","Declarative","Joined usuallypreferred represents usually preferred"),
    910:("Other","Declarative","First main predicate is copular, later can be set"),
    934:("Other","Declarative","Existential there are"),
    956:("Passive","Declarative","Generally preferred, passive interpretation"),
    1012:("Passive","Declarative","Joined berecalled represents be recalled"),
    1019:("Passive","Declarative","Joined iscreated represents is created"),
    1119:("Active","Imperative","Initial command show, later passive are shown"),
    1144:("Other","Declarative","Existential there will now appear"),
    1260:("Other","Declarative","First error is more useful, copular"),
    1285:("Other","Declarative","First main predicate is copular before colon"),
}
LINKING={152,178,962,965,1148,1193,1196}
AMBIGUOUS={108,411,693,867,951,956,977,1299}
METRICS=["ActiveShare","PassiveShare","DeclarativeActive","AllMainActive","AllMainPassive",
         "AnyPassive","AutoRootPassive","UnambiguousActive","PassivePer1000","ConstructionsPer1000"]


def summarize(units):
    def ratio(num,den):
        return num/den if den else None
    c=Counter(r["Voice"] for r in units)
    a,p=c["Active"],c["Passive"]
    n=len(units)
    words=sum(int(r["Length"]) for r in units)
    da=sum(r["Voice"]=="Active" and r["ReviewedKind"]=="Declarative" for r in units)
    amb=sum(r["Number"] in AMBIGUOUS and r["Voice"]=="Passive" for r in units)
    pred=sum(r["Predicates"] for r in units)
    any_p=sum(r["AnyPassive"] for r in units)
    auto=sum(r["RootPassive"] for r in units)
    return dict(Sentences=n,Words=words,Active=a,Passive=p,Other=c["Other"],ActiveImperatives=a-da,
                ActiveDeclaratives=da,VoiceDeclaratives=da+p,AutoRootCount=auto,AnyCount=any_p,
                PredicateCount=pred,ActiveShare=ratio(a,a+p),PassiveShare=ratio(p,a+p),
                DeclarativeActive=ratio(da,da+p),AllMainActive=a/n,AllMainPassive=p/n,
                AnyPassive=any_p/n,AutoRootPassive=auto/n,UnambiguousActive=ratio(a,a+p-amb),
                PassivePer1000=1000*p/words,ConstructionsPer1000=1000*pred/words)


def compare(scope,pairs,m):
    x,y=zip(*[(a[m],h[m]) for a,h in pairs if a[m] is not None and h[m] is not None])
    d=[a-b for a,b in zip(x,y)]
    u,v=sum(t>0 for t in d),sum(t<0 for t in d)
    r=dict(Scope=scope,Metric=m,N=len(d),AI=mean(x),Human=mean(y),Delta=mean(d),
           AI_higher=u,Tied=len(d)-u-v,Human_higher=v,Low="",High="",Sign_p="")
    if len(d)>5:
        rng=random.Random(2026)
        b=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(20000))
        p=min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        r.update(Low=b[499],High=b[19499],Sign_p=p)
    return r


def main():
    units,hits=parse()
    for r in units:
        i=r["Number"]
        if i in REVIEW:
            voice,kind,note=REVIEW[i]
        else:
            kind=r["Kind"]
            if r["RootPassive"]:
                voice,note="Passive","Root with passive dependency"
            elif kind=="Imperative":
                voice,note="Active","Reviewed affirmative or negative command"
            elif r["Lemma"]=="be" or i in LINKING:
                voice,note="Other","Copular, linking or existential"
            else:
                voice,note="Active","Lexical main predicate without passive morphology"
        r.update(Voice=voice,ReviewedKind=kind,Reason=note,Borderline=int(i in AMBIGUOUS))
    docs,pooled,diffs=[],[],[]
    pairs=defaultdict(dict)
    for group in ("AI","Human"):
        sub=[r for r in units if r["ID"].startswith(group[0])]
        labels=Counter(t for h in hits if h["ID"].startswith(group[0]) for t in h["Labels"].split())
        pooled.append(dict(Author=group,**summarize(sub),**{k:labels[k] for k in sorted(LABELS)}))
        with (ROOT/"ai_human_manual_corpora"/(group+" subcorpus.csv")).open(encoding="utf-8-sig",newline="") as f:
            for doc in csv.DictReader(f):
                doc.pop("Text")
                doc.update(summarize([r for r in sub if r["ID"]==doc["ID"]]))
                docs.append(doc)
                pairs[doc["Pair_ID"]][group]=doc
    scopes=defaultdict(list)
    for pid,g in sorted(pairs.items()):
        a,h=g["AI"],g["Human"]
        assert all(a[k]==h[k] for k in ("Task","Software"))
        scopes["All"].append((a,h))
        scopes[a["Task"]].append((a,h))
        if a["Software"].lower()!="reaper":scopes["Without_REAPER"].append((a,h))
        if min(a["VoiceDeclaratives"],h["VoiceDeclaratives"])>=5:
            scopes["AtLeast5Declaratives"].append((a,h))
        diffs.append(dict(Pair_ID=pid,Task=a["Task"],Software=a["Software"],AI_active=a["ActiveShare"],
                          Human_active=h["ActiveShare"],**{m+"_delta":a[m]-h[m] if a[m]!=None and h[m]!=None else None for m in METRICS}))
    assert len(docs)==40 and len(diffs)==20 and len(units)==1335
    stats=[compare(k,group,m) for k,group in scopes.items() for m in METRICS]
    for name,table in [("sentences",units),("documents",docs),("pooled",pooled),("pairs",diffs),("summary",stats)]:
        save(name,table)


if __name__=="__main__":
    main()
