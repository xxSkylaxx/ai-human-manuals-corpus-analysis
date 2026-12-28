"""Sentence length for the fixed manual corpus. Run with Anaconda Python + spaCy."""
from pathlib import Path
import csv
import math
import random
import statistics as st
from collections import defaultdict
import spacy
from pos_syntax import parse, classify, word, ROOT

OUT=ROOT/"sentence_length_results"
OUT.mkdir(exist_ok=True)
GROUPS=("AI","Human")
METRICS=("Mean","Median","SD","Le10","Gt20")


def save(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,9) if isinstance(v,float) else v for k,v in r.items()})


def measure(lengths):
    return dict(Sentences=len(lengths),Words=sum(lengths),Mean=st.mean(lengths),
                Median=st.median(lengths),SD=st.stdev(lengths) if len(lengths)>1 else None,
                Min=min(lengths),Max=max(lengths),Le10=st.mean(n<=10 for n in lengths),
                Gt20=st.mean(n>20 for n in lengths))


def revise(rows):
    # Reference indices are pinned by the source hashes and model/version in pos_syntax.
    edits={}
    def replace(i,j,reason,parts):
        assert not any(k in edits for k in range(i,j+1))
        assert rows[i]["ID"]==rows[j]["ID"]
        edits[i]=(j,reason,parts)
    def join(i,j,kind):
        replace(i,j,"Join split instruction or clause",[(kind," ".join(x["Text"] for x in rows[i:j+1]))])
    for i,j,kind in [(159,160,"Imperative"),(1084,1085,"Imperative"),(1267,1268,"Declarative"),
                     (1440,1441,"Imperative"),(1453,1455,"Imperative"),(1482,1484,"Imperative"),
                     (1623,1625,"Imperative"),(1655,1657,"Declarative"),(1672,1674,"Imperative"),
                     (1718,1720,"Declarative"),(1745,1747,"Imperative"),(1752,1753,"Imperative"),
                     (1761,1763,"Imperative")]:
        join(i,j,kind)
    for i,split in [(440,"Return"),(465,"Adjust"),(1357,"Right click")]:
        p,q=rows[i]["Text"].split(". "+split,1)
        replace(i,i,"Split after shortcut key",[("Imperative",p+"."),("Imperative",split+q)])
    p,q=rows[1034]["Text"].split(" Read ")
    replace(1034,1034,"Remove joined heading and split at URL punctuation",
            [("Imperative",p.removeprefix("Downloading REAPER")+"."),("Imperative","Read "+q)])
    p,q=rows[1036]["Text"].split(" downloading ")
    replace(1036,1036,"Restore After joined to purchase.php in original",
            [("Imperative",p+"."),("Declarative","After downloading "+q)])
    replace(1043,1044,"Join instruction and remove next list number",
            [("Imperative",rows[1043]["Text"]+" "+rows[1044]["Text"].removesuffix("5."))])
    replace(1049,1049,"Recover sentence ending in No before next numbered step",
            [("Declarative",rows[1049]["Text"].split(" Follow")[0])])
    replace(1096,1096,"Restore .desktop removed as section punctuation",
            [("Declarative",".desktop "+rows[1096]["Text"])])
    replace(1342,1342,"Remove joined heading",[("Declarative",rows[1342]["Text"].removeprefix("Recording MIDI"))])
    bullets=(rows[1343]["Text"]+" "+rows[1344]["Text"]).split("\uf0b7")[1:]
    assert len(bullets)==5
    replace(1343,1344,"Rejoin MIDI In and split five bullets",[("Declarative",p.strip()) for p in bullets])
    replace(1377,1377,"Recover first sentence before joined For",
            [("Declarative",rows[1377]["Text"].split(".For ")[0]+".")])
    nlp=spacy.load("en_core_web_sm",disable=["ner","lemmatizer"])
    original=[]
    revised=[]
    audit=[]
    skip=-1
    for i,r in enumerate(rows):
        keep=r["Category"] not in ("Excluded","Fragment")
        kind="Imperative" if r["Category"]=="Imperative" else "Declarative"
        record=dict(ID=r["ID"],Source=r["Unit"],Part=1,Kind=kind,
                    Length=len(r["Pattern"].split()),Text=r["Text"])
        if keep:original.append(record)
        if i<=skip:continue
        if i not in edits:
            if keep:revised.append(record)
            continue
        skip,reason,parts=edits[i]
        block=rows[i:skip+1]
        ids=" ".join(x["Unit"] for x in block)
        audit.append(dict(ID=r["ID"],Units=ids,Reason=reason,
                          Before=" | ".join(x["Text"] for x in block),After=" | ".join(p for _,p in parts)))
        for j,(k,p) in enumerate(parts,1):
            revised.append(dict(ID=r["ID"],Source=ids,Part=j,Kind=k,
                                Length=sum(word(t) for t in nlp(p)),Text=p))
    assert len(original)==1317 and len(audit)==len(edits)
    save("boundary_review",audit)
    return revised,original


def compare(scope,metric,pairs):
    a,h=zip(*[(x[metric],y[metric]) for x,y in pairs if x[metric]!=None and y[metric]!=None])
    delta=[x-y for x,y in zip(a,h)]
    u,v=sum(t<0 for t in delta),sum(t>0 for t in delta)
    r=dict(Scope=scope,Metric=metric,N=len(a),AI=st.mean(a),Human=st.mean(h),Delta=st.mean(delta),
           AI_lower=u,Tied=len(a)-u-v,Human_lower=v,Low="",High="",Sign_p="")
    if len(a)>5:
        rng=random.Random(2026)
        b=sorted(sum(rng.choices(delta,k=len(a)))/len(a) for _ in range(20000))
        p=min(1,2*sum(math.comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        r.update(Low=b[499],High=b[19499],Sign_p=p)
    return r


def main():
    rows=parse()
    classify(rows)
    revised,original=revise(rows)
    meta={}
    for g in GROUPS:
        with (ROOT/"ai_human_manual_corpora"/(g+" subcorpus.csv")).open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                r.pop("Text")
                meta[r["ID"]]=r
    save("sentences",revised)
    docs,summary,pooled,diffs=[],[],[],[]
    for scope,records in [("Reviewed",revised),("Prior",original),
                         ("Imperative",[r for r in revised if r["Kind"]=="Imperative"]),
                         ("Declarative",[r for r in revised if r["Kind"]=="Declarative"])]:
        by_id=defaultdict(list)
        for r in records:by_id[r["ID"]].append(r["Length"])
        pairs=defaultdict(dict)
        for k,vals in sorted(by_id.items()):
            d=dict(Scope=scope,**meta[k],**measure(vals))
            docs.append(d)
            pairs[d["Pair_ID"]][d["Author"]]=d
        for g in GROUPS:
            pooled.append(dict(Scope=scope,Author=g,**measure([r["Length"] for r in records if meta[r["ID"]]["Author"]==g])))
        groups=defaultdict(list)
        for pid,p in sorted(pairs.items()):
            if len(p)!=2:continue
            a,h=[p[g] for g in GROUPS]
            assert all(a[k]==h[k] for k in ("Task","Software"))
            if scope in ("Imperative","Declarative") and min(a["Sentences"],h["Sentences"])<5:continue
            groups[scope].append((a,h))
            if scope=="Reviewed":
                groups[a["Task"]].append((a,h))
                if a["Software"].lower()!="reaper":groups["Without_REAPER"].append((a,h))
                if pid!="P018":groups["Without_P018"].append((a,h))
                row=dict(Pair_ID=pid,Software=a["Software"],Task=a["Task"])
                for m in METRICS:
                    row.update({m+"_AI":a[m],m+"_Human":h[m],m+"_Delta":a[m]-h[m]})
                diffs.append(row)
        summary.extend(compare(s,m,p) for s,p in groups.items() for m in METRICS)
    assert len(diffs)==20
    for name,table in [("documents",docs),("summary",summary),("pooled",pooled),("pairs",diffs)]:
        save(name,table)


if __name__=="__main__":
    main()
