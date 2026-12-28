"""Run with Anaconda Python, spaCy and en_core_web_sm. Review labels apply to these 40 manuals."""
import csv
import re
from pathlib import Path
from statistics import mean
from math import comb
import spacy
from density_modifiers import clean, word

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "politeness_results"
OUT.mkdir(exist_ok=True)
groups = ("AI", "Human")

def read(path):
    with (ROOT/path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(name, rows):
    with (OUT/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

core = re.compile(r"\b(?:please|kindly|thanks?|thankful|grateful|appreciate[ds]?|sorry|apologi[sz]e|apologies|pardon|excuse me|if you (?:don't|do not) mind|(?:could|would|can|will) you|would you mind|feel free|do not hesitate|don't hesitate|be so kind|we ask that|we request that|it would be helpful)\b",re.I)
screen = re.compile(r"\b(?:welcome|if you (?:wish|prefer|like)|if you'd like|you (?:could|might|may)|consider|perhaps|possibly|let us know|would|could)\b",re.I)
roles = {"H013:864": "Version guidance", "H017:265": "Cross-reference",
         "H019:349": "Attachment restriction in app workflow",
         "H019:580": "Attachment restriction in web workflow"}
manuals = [r for g in groups for r in read(f"ai_human_manual_corpora/{g} subcorpus.csv")]
units = read("voice_results/sentences.csv")
baseline = {r["ID"]:int(r["Words"]) for r in read("density_results/documents.csv")}
nlp = spacy.load("en_core_web_sm", disable=["ner","lemmatizer"])
docs, hits, extra = [], [], []
for r,doc in zip(manuals,nlp.pipe([clean(r["Text"]) for r in manuals], batch_size=4)):
    meta = {k:r[k] for k in ("ID","Pair_ID","Software","Task","Author")}
    key = r["ID"]
    n = sum(word(t) for t in doc)
    assert n == baseline[key]
    text = doc.text
    for m in screen.finditer(text):
        extra.append(dict(**meta,Offset=m.start(),Node=m.group(),Left=text[max(0,m.start()-80):m.start()],
                          Right=text[m.end():m.end()+100],Included=0))
    sentences = [s for s in units if s["ID"]==key]
    counts = [len(core.findall(s["Text"])) for s in sentences]
    matched = [s for s,k in zip(sentences,counts) for _ in range(k)]
    found = list(core.finditer(text))
    assert len(found)==len(matched)==len(core.findall(r["Text"].replace("’","'"))), key
    for m,s in zip(found,matched):
        t = doc.char_span(*m.span())[0]
        loc = f"{key}:{t.i}"
        assert m.group().lower()=="please" and t.head.lower_ in ("use","see","do")
        assert s["Text"] in text.replace("\n"," ") and "please" in s["Text"]
        hits.append(dict(**meta,Location=loc,Number=s["Number"],Node=t.text,POS=t.pos_,
                         Dependency=t.dep_,Head=t.head.text,Function=roles[loc],Text=s["Text"]))
    k = len(found)
    docs.append(dict(**meta,Words=n,Markers=k,Per1000=1000*k/n,Units=len(sentences),
                     MarkedUnits=sum(bool(c) for c in counts),DistinctMarkedTexts=len({s["Text"] for s in matched}),
                     Stacked=sum(c>=2 for c in counts),Adjacent=sum(bool(a and b) for a,b in zip(counts,counts[1:]))))
assert {h["Location"] for h in hits}==set(roles)
save("kwic",hits)
save("screen",extra)
save("documents",docs)
summary=[]
for task in ["All",*dict.fromkeys(r["Task"] for r in docs)]:
    sets = [[r for r in docs if r["Author"]==g and task in ("All",r["Task"])] for g in groups]
    assert [r["Pair_ID"] for r in sets[0]]==[r["Pair_ID"] for r in sets[1]]
    for g,rows in zip(groups,sets):
        totals={k:sum(r[k] for r in rows) for k in ("Words","Markers","Units","MarkedUnits","DistinctMarkedTexts","Stacked","Adjacent")}
        summary.append(dict(Task=task,Author=g,Documents=len(rows),WithMarker=sum(r["Markers"]>0 for r in rows),
                            **totals,Pooled1000=1000*totals["Markers"]/totals["Words"],
                            Mean1000=mean(r["Per1000"] for r in rows)))
    if task=="All":
        diffs=[a["Per1000"]-h["Per1000"] for a,h in zip(*sets)]
        u,v=sum(d>0 for d in diffs),sum(d<0 for d in diffs)
        p=min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        print("AI higher, Human higher, ties, sign p",u,v,len(diffs)-u-v,p)
save("summary",summary)
print(*summary[:2],sep="\n")
