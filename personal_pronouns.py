"""Run with Anaconda Python and spaCy 3.8.5. KWIC windows use eligible words."""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
from math import comb
from statistics import mean
import random
import csv
import spacy
from density_modifiers import word,clean

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"pronoun_results"
OUT.mkdir(exist_ok=True)
GROUPS=("AI","Human")
SETS={
    "First":"i me my mine myself we us our ours ourselves",
    "Second":"you your yours yourself yourselves",
    "Third":"he him his himself she her hers herself it its itself they them their theirs themself themselves"
}
PERSON={form:p for p,forms in SETS.items() for form in forms.split()}
EXCLUDE={"A013:313":"Shortcut","H002:137":"Button","H016:210":"Error quote",
         "H016:212":"Error quote","H016:292":"Placeholder","H016:303":"Placeholder"}
ROLES={
    "Reader scenario":"H004:5 H004:35 H004:469 H020:7 H020:15 H020:100",
    "Writer or team":"H004:391 H004:420 H004:560 H018:6 H018:105 H018:230",
    "Guided demonstration":"H010:456 H012:282 H012:474 H012:709",
    "Generic users":"H006:66",
    "Other people":"H016:642",
    "Impersonal it":"H001:426 H004:306 H007:327 H007:382 H012:635 H015:28 H018:65 H018:214 H019:163"
}
ROLE={k:role for role,keys in ROLES.items() for k in keys.split()}
RATES=["First","Second","Third","You","Your","Writer","Guide","Scenario","SecondRaw",
       "ThirdWithoutDummy","SecondPlain","FirstPlain","ThirdPlain"]
METRICS=RATES+["SecondOnly","FirstAndSecond","WriterAndSecond","GuideAndSecond"]


def save(name,rows):
    with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in r.items()})


def compare(scope,pairs,key):
    x,y=zip(*[(a[key],h[key]) for a,h in pairs])
    delta=[a-b for a,b in zip(x,y)]
    u,v=sum(d>0 for d in delta),sum(d<0 for d in delta)
    out=dict(Scope=scope,Metric=key,N=len(x),AI=mean(x),Human=mean(y),Delta=mean(delta),
             AI_higher=u,Ties=len(x)-u-v,Human_higher=v,Low="",High="",Sign_p="")
    if len(x)>5:
        rng=random.Random(2026)
        b=sorted(sum(rng.choices(delta,k=len(x)))/len(x) for _ in range(20000))
        p=min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        out.update(Low=b[499],High=b[19499],Sign_p=p)
    return out


def inspect(r,doc,kwic):
    key=r["ID"]
    toks=[t for t in doc if word(t)]
    n=len(toks)
    counts=Counter()
    for j,t in enumerate(toks):
        w=t.lower_
        if w not in PERSON:continue
        loc=f"{key}:{t.i}"
        p=PERSON[w]
        role=EXCLUDE.get(loc) or ROLE.get(loc) or {"Second":"Direct reader","Third":"Entity or situation"}.get(p)
        assert role and t.pos_=="PRON"
        left=toks[max(0,j-5):j]
        right=toks[j+1:j+6]
        valid=loc not in EXCLUDE
        kwic.append(dict(ID=key,Pair_ID=r["Pair_ID"],Author=r["Author"],Task=r["Task"],
                         Location=loc,Person=p,Role=role,Included=int(valid),
                         Left=" ".join(v.text for v in left),Node=t.text,Right=" ".join(v.text for v in right),
                         Next=right[0].lower_ if right else "",Form=w,POS=t.pos_,Tag=t.tag_,
                         Dependency=t.dep_,Head=t.head.text,
                         Context=" ".join(doc.text[max(0,t.idx-85):t.idx+len(t)+85].split())))
        counts[p+"Raw"]+=1
        if not valid:continue
        counts[p]+=1
        counts["You"]+=w=="you"
        counts["Your"]+=w=="your"
        counts["Writer"]+=role=="Writer or team"
        counts["Guide"]+=role=="Guided demonstration"
        counts["Scenario"]+=role=="Reader scenario"
        counts["ThirdWithoutDummy"]+=p=="Third" and role!="Impersonal it"
        counts["SecondPlain"]+=p=="Second" and w not in ("your","yours")
        counts["FirstPlain"]+=p=="First" and w not in ("my","mine","our","ours")
        counts["ThirdPlain"]+=p=="Third" and w not in ("his","hers","their","theirs","its") and t.dep_!="poss"
    row=dict(**r,Words=n,FirstRaw_n=counts["FirstRaw"],Total=sum(counts[k] for k in SETS))
    for k in RATES:
        row[k+"_n"]=counts[k]
        row[k]=1000*counts[k]/n
    row.update(SecondOnly=int(counts["Second"]>0 and not counts["First"]),
               FirstAndSecond=int(counts["Second"]>0 and counts["First"]>0),
               WriterAndSecond=int(counts["Second"]>0 and counts["Writer"]+counts["Guide"]>0),
               GuideAndSecond=int(counts["Second"]>0 and counts["Guide"]>0))
    return row


def main():
    nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer"])
    assert (spacy.__version__,nlp.meta["version"])==("3.8.5","3.8.0")
    data=[]
    for g,digest in zip(GROUPS,["1b384fbd946377f0","ab47bd3099ea3556"]):
        path=ROOT/"ai_human_manual_corpora"/(g+" subcorpus.csv")
        if not sha256(path.read_bytes()).hexdigest().startswith(digest):
            raise ValueError("Revisit concordance indices for modified input.")
        with path.open(encoding="utf-8-sig",newline="") as f:
            data.extend(csv.DictReader(f))
    kwic=[]
    docs=[inspect(r,doc,kwic) for r,doc in zip(data,nlp.pipe([clean(x.pop("Text")) for x in data],batch_size=4))]
    assert (set(ROLE)|set(EXCLUDE))<={r["Location"] for r in kwic}
    assert len(docs)==40 and sum(r["Words"] for r in docs)==19536
    valid=[r for r in kwic if r["Included"]]
    tables={}
    for name,field in [("forms","Form"),("roles","Role"),("distribution","Person")]:
        rows=[]
        for key in sorted({r[field] for r in valid}):
            row={field:key}
            for g in GROUPS:
                allg=[r for r in valid if r["Author"]==g]
                hits=[r for r in allg if r[field]==key]
                words=sum(r["Words"] for r in docs if r["Author"]==g)
                row[g+"_count"]=len(hits)
                row[g+"_docs"]=len({r["ID"] for r in hits})
                row[g+"_share"]=len(hits)/len(allg)
                row[g+"_pooled1000"]=1000*len(hits)/words
            rows.append(row)
        tables[name]=rows
    neighbors=[]
    for g in GROUPS:
        for node in ["you","your","we","it","they"]:
            hits=[r for r in valid if r["Author"]==g and r["Form"]==node and r["Next"]]
            for nxt,count in Counter(r["Next"] for r in hits).most_common():
                neighbors.append(dict(Author=g,Node=node,NextWord=nxt,Count=count,
                    Documents=len({r["ID"] for r in hits if r["Next"]==nxt})))
    pairs=defaultdict(dict)
    for d in docs:pairs[d["Pair_ID"]][d["Author"]]=d
    scopes=defaultdict(list)
    differences=[]
    for pid,group in sorted(pairs.items()):
        a,h=[group[g] for g in GROUPS]
        assert all(a[k]==h[k] for k in ("Software","Task"))
        for s in ["All",a["Task"]]+(["Without_REAPER"] if a["Software"].lower()!="reaper" else []):
            scopes[s].append((a,h))
        differences.append(dict(Pair_ID=pid,Task=a["Task"],Software=a["Software"],
                                **{m+"_delta":a[m]-h[m] for m in METRICS}))
    assert len(differences)==20
    tables.update(kwic=kwic,documents=docs,pairs=differences,neighbors=neighbors,
                  summary=[compare(s,p,k) for s,p in scopes.items() for k in METRICS])
    tables["profiles"]=[dict(ID=r["ID"],Task=r["Task"],First=r["First_n"],Second=r["Second_n"],
        Third=r["Third_n"],AuthorTeam=r["Writer_n"],SharedDemo=r["Guide_n"],ReaderScenario=r["Scenario_n"],
        Profile="First + second" if r["FirstAndSecond"] else "Second without first" if r["SecondOnly"]
        else "First without second" if r["First_n"] else "No first or second") for r in docs]
    for name,rows in tables.items():save(name,rows)


if __name__=="__main__":
    main()
