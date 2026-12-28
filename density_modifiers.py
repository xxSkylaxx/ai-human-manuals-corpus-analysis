"""Run with Anaconda Python, spaCy 3.8.5 and en_core_web_sm 3.8.0."""
from pathlib import Path
from collections import Counter
from itertools import groupby
from statistics import mean
from math import comb
import csv
import random
import re
import unicodedata
import spacy
import hashlib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "density_results"
CONTENT = ("NOUN", "PROPN", "VERB", "ADJ", "ADV")
GROUPS = ("AI", "Human")
INTRO = re.compile(r"(?:^|(?<=[.!?])\s+|(?<=\n))(?:(?:for example|for instance), )?((?:after|before|when|while|by|once|if|without) [a-z]+(?:ing|ed)\b[^,\n.!?]{0,85},)",re.I|re.M)
FOCUS = re.compile(r"(?<![\w-])only(?![\w-])", re.I)
DEGREE = re.compile(r"(?<![\w-])(?:just|simply|very|extremely|quite|really|completely|absolutely|totally|basically|highly|fairly|essentially|particularly|especially|perfectly|exactly|merely)(?![\w-])", re.I)


def clean(raw):
    s = unicodedata.normalize("NFKC", raw).replace("’", "'")
    s = re.sub(r"(?:https?://|www\.)\S+", " ", s, flags=re.I)
    s = re.sub(r"(?m)^[ \t]*(?:#+|[-•]|[0-9]+(?:\.[0-9]+)*[.)]?)\s+(?=[^\d\s])", "", s)
    return "\n".join(" ".join(line.translate(str.maketrans("", "", "*\x60#|")).split())
                     for line in s.splitlines() if line.strip())


def save(name, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v,8) if isinstance(v,float) else v for k,v in r.items()})


def word(t):
    return t.pos_ not in ("PUNCT","SPACE","SYM","NUM") and any(c.isalpha() for c in t.text)


def context(s, start, end):
    return " ".join(s[max(0,start-75):end+95].split())


def analyze(r, doc, tokens, review):
    key = r["ID"]
    words = [t for t in doc if word(t)]
    tags = Counter(t.pos_ for t in words)
    n = len(words)
    num = sum(tags[k] for k in CONTENT)
    alpha = [t for t in words if t.is_alpha]
    for t in words:
        tokens.append(dict(ID=key, Index=t.i, Token=t.text, POS=t.pos_, Content=int(t.pos_ in CONTENT),
                           Dependency=t.dep_, Head_index=t.head.i, Head=t.head.text))
    am = sum(t.dep_=="amod" for t in words)
    ad = sum(t.dep_=="advmod" for t in words)
    stats = dict(**r, Words=n, Content=num, **{k:tags[k] for k in CONTENT},
                 Density=num/n, NoPROPN=(num-tags["PROPN"])/n,
                 Alphabetic=sum(t.pos_ in CONTENT for t in alpha)/len(alpha),
                 AdjAdv100=100*(tags["ADJ"]+tags["ADV"])/n,
                 amod=am, advmod=ad, amod100=100*am/n, advmod100=100*ad/n,
                 Mod100=100*(am+ad)/n)
    for label, pattern in [("Only",FOCUS),("Emphasis",DEGREE),("Intro",INTRO)]:
        hits = list(pattern.finditer(doc.text))
        stats[label] = len(hits)
        for j,m in enumerate(hits,1):
            review.append(dict(ID=key, Screen=label, Hit=j, Match=m.group().strip(),
                               Context=context(doc.text,m.start(),m.end())))
    multi = 0
    for head in words:
        mods = sorted([t for t in head.children if t.dep_ in ("amod","advmod") and word(t)],key=lambda t:t.i)
        if len(mods)>=2:
            multi += 1
            review.append(dict(ID=key,Screen="SharedHead",Hit=multi,
                        Match=" + ".join(t.text for t in mods)+" -> "+head.text,
                        Context=context(doc.text,head.idx,head.idx+len(head))))
    stats.update(SharedHead=multi,SharedHead100=100*multi/n)
    return stats


def summarize(scope,pairs,metric):
    a,h = zip(*[(x[metric],y[metric]) for x,y in pairs])
    d = [x-y for x,y in zip(a,h)]
    u,v = sum(x>0 for x in d),sum(x<0 for x in d)
    row = dict(Scope=scope, Metric=metric, N=len(d), AI=mean(a),Human=mean(h),Delta=mean(d),
               AI_higher=u,Tie=len(d)-u-v,Human_higher=v,CI_low="",CI_high="",Sign_p="")
    if scope=="All":
        rng = random.Random(2026)
        b = sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(20000))
        p = min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
        row.update(CI_low=b[499],CI_high=b[19499],Sign_p=p)
    return row


def annotate(review,stats):
    # Context-specific editorial judgments for this snapshot. Not a grammar checker.
    notes = {
        "Excess": {
            "A013 SharedHead 2":"other possible completions → other completions",
            "A015 SharedHead 8":"three-dimensional spherical object → sphere",
            "H001 Emphasis 1":"perfectly possible → possible",
            "H004 SharedHead 2":"also always manually install → manually install",
            "H006 Emphasis 1":"will just work → will work",
            "H006 SharedHead 1":"many different types → many types",
            "H007 Emphasis 1":"Completely undo all → Undo all",
            "H009 Emphasis 1":"very useful → useful",
            "H010 Emphasis 1":"very next section → next section",
            "H010 SharedHead 1":"several different sources → several sources",
            "H014 Emphasis 1":"If you just want to quickly add → If you want to quickly add",
            "H014 Emphasis 2":"Simply select → Select",
            "H015 Emphasis 1":"just move → move",
            "H018 Emphasis 3":"really want → want",
            "H019 Emphasis 1":"absolutely required → required",
            "H019 Emphasis 2":"absolutely required → required (repeated passage)",
        },
        "Attachment": {
            "H007 Intro 1":"When Auto-Save Preferences is disabled, a Save Preferences button appears.",
            "H007 Intro 2":"After you run Load Factory Preferences, auto-save is disabled for the current session.",
            "H013 Intro 1":"When you change a class from Point to Point3D, Copilot will suggest adding a z variable.",
            "H013 Intro 2":"After you accept the change, Copilot NES recommends adding z to the distance calculation.",
            "H019 Intro 1":"Before reporting a bug, take these steps to confirm the issue.",
        },
        "Scope": {
            "H003 Only 1":"Trust only projects from sources you know.",
            "H004 Only 1":"We provide support only for the official tarball and zotero-deb.",
            "H007 Only 1":"This resets only the preferences.",
            "H018 Only 1":"The Zotero servers store only the most recent version of your libraries.",
            "H019 Only 1":"Attach a video only if it is required to show the issue.",
            "H019 Only 2":"Attach a video only if it is required to show the issue. (repeated passage)",
        },
        "NotIntro": {
            "A019 Intro 3":"Full conditional with a gerund subject",
            "H004 Intro 2":"Full conditional with explicit subject",
            "H004 Intro 3":"Full conditional with explicit subject",
        },
        "Borderline": {
            "H020 Intro 2":"GIMP may itself be the exporter.",
            "H020 Intro 4":"GIMP may itself be the exporter.",
        },
    }
    lookup = {k:(label,v) for label,items in notes.items() for k,v in items.items()}
    for r in review:
        k = f"{r['ID']} {r['Screen']} {r['Hit']}"
        r["Decision"],r["Editorial_note"] = lookup.pop(k,("NoFlag",""))
    assert not lookup
    for r in stats:
        hits = Counter(v["Decision"] for v in review if v["ID"]==r["ID"])
        for k in ("Excess","Attachment","Scope"):
            r[k] = hits[k]
            r[k+"1000"] = 1000*hits[k]/r["Words"]
        r["IntroEligible"] = r["Intro"]-hits["NotIntro"]


def main():
    OUT.mkdir(exist_ok=True)
    nlp = spacy.load("en_core_web_sm",disable=["ner","lemmatizer"])
    if (spacy.__version__,nlp.meta["version"])!=("3.8.5","3.8.0"):
        raise ValueError("Review coding before changing spaCy or model version.")
    rows, texts, tokens, review = [], [], [], []
    for g in GROUPS:
        path = ROOT/"ai_human_manual_corpora"/f"{g} subcorpus.csv"
        expected = {"AI":"1b384fbd946377f0","Human":"ab47bd3099ea3556"}
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(expected[g]):
            raise ValueError("Data changed. Recheck the editorial notes.")
        with path.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                assert r["Author"]==g
                texts.append(clean(r.pop("Text")))
                rows.append(r)
    stats = [analyze(r,doc,tokens,review) for r,doc in zip(rows,nlp.pipe(texts,batch_size=4))]
    annotate(review,stats)
    pairs = []
    for pid, group in groupby(sorted(stats,key=lambda r:r["Pair_ID"]),lambda r:r["Pair_ID"]):
        a,h = group
        assert (a["Author"],h["Author"])==GROUPS and all(a[k]==h[k] for k in ("Task","Software"))
        pairs.append((a,h))
    assert len(pairs)==20
    scopes = {"All":pairs}
    for pair in pairs:
        scopes.setdefault(pair[0]["Task"],[]).append(pair)
    metrics = ["Density","NoPROPN","Alphabetic","AdjAdv100","amod100","advmod100","Mod100","SharedHead100",
               "Excess1000","Attachment1000","Scope1000"]
    save("documents",stats)
    save("tokens",tokens)
    save("screens",review)
    save("summary",[summarize(k,v,m) for k,v in scopes.items() for m in metrics])
    save("pairs",[dict(Pair_ID=a["Pair_ID"],Software=a["Software"],Task=a["Task"],
                      **{m:a[m]-h[m] for m in metrics}) for a,h in pairs])
    pooled=[]
    for g in GROUPS:
        counts={k:sum(r[k] for r in stats if r["Author"]==g) for k in
                ("Words","Content",*CONTENT,"amod","advmod","Only","Emphasis","SharedHead","Intro","IntroEligible","Excess","Attachment","Scope")}
        pooled.append(dict(Author=g,**counts,Density=counts["Content"]/counts["Words"]))
    save("pooled",pooled)
    print(spacy.__version__, nlp.meta["version"],len(tokens),len(review))


if __name__=="__main__":
    main()
