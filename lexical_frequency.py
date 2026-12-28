"""Python 3.12, wordfreq 3.1.1. Reuse the audited spaCy token export."""
import csv
import sys
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".frequency_lib"))
from wordfreq import get_frequency_dict, freq_to_zipf

SRC = ROOT / "density_results"
OUT = ROOT / "frequency_results"
OUT.mkdir(exist_ok=True)
GROUPS = ["AI","Human"]
MAIN = "Content_no_PROPN"


def read(name):
    with (SRC / (name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(v,8) if isinstance(v,float) else v for k,v in row.items()})


def metrics(words, z):
    scores = [z[w] for w in words if w in z]
    assert scores
    return dict(Eligible=len(words),Matched=len(scores),Unmatched=len(words)-len(scores),
                Coverage=len(scores)/len(words),MeanZipf=mean(scores),
                Below3=mean(s<3 for s in scores),Below4=mean(s<4 for s in scores),
                AtLeast5=mean(s>=5 for s in scores),
                Letters=mean(map(len,words)),Long7=mean(len(w)>=7 for w in words))


def compare(label,scope,pairs,metric):
    x,y=zip(*[(a[metric],h[metric]) for a,h in pairs])
    d=[a-h for a,h in zip(x,y)]
    u,v=sum(t>0 for t in d),sum(t<0 for t in d)
    out=dict(View=label,Scope=scope,Metric=metric,Pairs=len(d),AI=mean(x),Human=mean(y),
             Delta=mean(d),AI_higher=u,Tied=len(d)-u-v,Human_higher=v,Low="",High="",Sign_p="")
    if scope=="All":
        n=u+v
        p=min(1,2*sum(comb(n,i) for i in range(min(u,v)+1))/2**n)
        rng=random.Random(2026)
        b=sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(20000))
        out.update(Low=b[499],High=b[19499],Sign_p=p)
    return out


def main():
    freq=get_frequency_dict("en","large")
    z={k:round(freq_to_zipf(v),2) for k,v in freq.items()}
    docs=read("documents")
    tokens=read("tokens")
    grouped=defaultdict(list)
    for r in tokens:
        w=r["Token"].casefold()
        alpha=r["Token"].isalpha()
        main=alpha and r["POS"] in {"NOUN","VERB","ADJ","ADV"}
        r.update(Form=w,Alpha=int(alpha),Primary=int(main),Zipf=z.get(w,"") if alpha else "",
                 Status="Nonalpha" if not alpha else "Matched" if w in z else "Unmatched")
        grouped[r["ID"]].append(r)
    assert len(grouped)==len(docs)==40
    assert all(len(grouped[d["ID"]])==int(d["Words"]) for d in docs)
    views={
        MAIN:lambda t:t["Primary"],
        "All_words":lambda t:t["Alpha"],
        "Content_with_PROPN":lambda t:t["Alpha"] and t["Content"]=="1",
        "Distinct_content_forms":lambda t:t["Primary"],
        "Content_no_caps_or_single":lambda t:t["Primary"] and len(t["Token"])>1 and not t["Token"].isupper(),
    }
    results,paired,summary,pooled=[],[],[],[]
    keep=["ID","Pair_ID","Author","Software","Task"]
    keys=["MeanZipf","Below4","Below3","AtLeast5","Letters","Long7","Coverage"]
    counts={g:Counter() for g in GROUPS}
    in_docs=defaultdict(list)
    for label,accept in views.items():
        by_pair=defaultdict(dict)
        pool=defaultdict(list)
        for d in docs:
            words=[r["Form"] for r in grouped[d["ID"]] if accept(r)]
            if label=="Distinct_content_forms":
                words=sorted(set(words))
            if label==MAIN:
                counts[d["Author"]].update(words)
                for w in set(words):
                    in_docs[w].append(d["ID"])
            pool[d["Author"]].extend(words)
            row=dict(View=label,**{k:d[k] for k in keep},**metrics(words,z))
            results.append(row)
            by_pair[d["Pair_ID"]][d["Author"]]=row
        for g in GROUPS:
            pooled.append(dict(View=label,Author=g,**metrics(pool[g],z)))
        scopes=defaultdict(list)
        assert len(by_pair)==20
        for pid,group in sorted(by_pair.items()):
            a,h=[group[g] for g in GROUPS]
            assert all(a[k]==h[k] for k in ("Software","Task"))
            scopes["All"].append((a,h))
            scopes[a["Task"]].append((a,h))
            paired.append(dict(View=label,Pair_ID=pid,Software=a["Software"],Task=a["Task"],
                               **{m:a[m]-h[m] for m in keys}))
        for scope,pairs in scopes.items():
            summary.extend(compare(label,scope,pairs,m) for m in keys)
    forms=[]
    primary=[r for r in results if r["View"]==MAIN]
    clean_pairs=[]
    for pid in sorted({r["Pair_ID"] for r in primary}):
        a,h=sorted([r for r in primary if r["Pair_ID"]==pid],key=lambda r:r["Author"])
        if min(a["Coverage"],h["Coverage"])>=0.95:
            clean_pairs.append((a,h))
    summary.extend(compare("Coverage_at_least_95","All",clean_pairs,m) for m in keys)
    for pos in ("NOUN","VERB","ADJ","ADV"):
        matching=defaultdict(dict)
        for d in docs:
            values=[z[t["Form"]] for t in grouped[d["ID"]] if t["Primary"] and t["POS"]==pos and t["Form"] in z]
            if values:
                matching[d["Pair_ID"]][d["Author"]]={"MeanZipf":mean(values)}
        both=[(g["AI"],g["Human"]) for g in matching.values() if len(g)==2]
        summary.append(compare(pos,"All",both,"MeanZipf"))
    for w,ids in sorted(in_docs.items()):
        forms.append(dict(Form=w,Zipf=z.get(w,""),AI=counts["AI"][w],Human=counts["Human"][w],
                          AI_docs=sum(i.startswith("A") for i in ids),Human_docs=sum(i.startswith("H") for i in ids),
                          IDs=" ".join(ids)))
    for name,data in [("summary",summary),("pooled",pooled),("documents",results),
                      ("pairs",paired),("forms",forms),("tokens",tokens)]:
        save(name,data)
    print(len(tokens),"tokens,",len(forms),"primary forms,",len(views),"views")


if __name__=="__main__":
    main()
