"""Run with Python 3.9+ from any directory. Standard library only."""
import csv
import math
import random
import re
import statistics as stats
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "ai_human_manual_corpora"
OUT = ROOT / "lexical_results"
GROUPS = ("AI", "Human")
WINDOWS = (25, 50, 100)
METRICS = ["Tokens", "Types", "TTR"] + [f"MATTR{w}" for w in WINDOWS]
URL = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.I)
WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")
NAME = re.compile(r"\b(?:Visual Studio Code|VS Code)\b", re.I)


def tokenize(text):
    s = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return [t for t in WORD.findall(URL.sub(" ", s)) if any(c.isalpha() for c in t)]


def mattr(words, w):
    if len(words) < w:
        raise ValueError(f"Only {len(words)} tokens for window {w}")
    counts = Counter(words[:w])
    total = len(counts)
    for i in range(w, len(words)):
        old = words[i-w]
        counts[old] -= 1
        if not counts[old]:
            del counts[old]
        counts[words[i]] += 1
        total += len(counts)
    return total / (w * (len(words)-w+1))


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


def summarize(scope, pairs, metric):
    a, h = zip(*[(x[metric], y[metric]) for x, y in pairs])
    d = [x-y for x, y in zip(a, h)]
    pos = sum(x > 0 for x in d)
    neg = sum(x < 0 for x in d)
    row = dict(Scope=scope, Metric=metric, N=len(d), AI_mean=stats.mean(a),
               Human_mean=stats.mean(h), AI_SD=stats.stdev(a), Human_SD=stats.stdev(h),
               Mean_AI_minus_Human=stats.mean(d), AI_higher=pos, Human_higher=neg,
               Ties=len(d)-pos-neg, CI_low="", CI_high="", Sign_p_two_sided="")
    if scope == "All" and metric not in ("Tokens", "Types"):
        rng = random.Random(2026)
        boot = sorted(sum(rng.choices(d, k=len(d)))/len(d) for _ in range(20000))
        n = pos + neg
        p = min(1, 2*sum(math.comb(n, i) for i in range(min(pos, neg)+1))/2**n)
        row.update(CI_low=boot[499], CI_high=boot[19499], Sign_p_two_sided=p)
    return row


def main():
    OUT.mkdir(exist_ok=True)
    docs, pooled, terms, contexts, freq = {}, [], [], [], []
    repeats = {g: Counter() for g in GROUPS}
    for group in GROUPS:
        corpus = Counter()
        with (SRC / f"{group} subcorpus.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                raw = r.pop("Text")
                key = r["Pair_ID"], group
                if key in docs or r["Author"] != group:
                    raise ValueError(key)
                words = tokenize(raw)
                counts = Counter(words)
                corpus.update(counts)
                docs[key] = dict(r, Tokens=len(words), Types=len(counts), TTR=len(counts)/len(words),
                                 **{f"MATTR{w}": mattr(words, w) for w in WINDOWS})
                freq.extend(dict(ID=r["ID"], Word=t, Count=n) for t, n in counts.most_common())
                # Independent direct check, plus attribution of non-first tokens in each window.
                for w in WINDOWS:
                    nw = len(words)-w+1
                    unique = 0
                    extra = Counter()
                    for start in range(nw):
                        window = Counter(words[start:start+w])
                        unique += len(window)
                        if w == 50:
                            for t, n in window.items():
                                if n > 1:
                                    extra[t] += n-1
                    assert math.isclose(unique/(nw*w), docs[key][f"MATTR{w}"])
                    if w == 50:
                        assert sum(extra.values()) == nw*w-unique
                        for t, n in extra.items():
                            repeats[group][t] += n/nw
                if r["Software"] == "VS Code":
                    s = " ".join(URL.sub(" ", raw).split())
                    hits = list(NAME.finditer(s))
                    full = sum(m.group().casefold()=="visual studio code" for m in hits)
                    short = len(hits)-full
                    terms.append(dict(r, Full=full, Short=short, Dominant_share=max(full, short)/len(hits)))
                    for m in hits:
                        contexts.append(dict(ID=r["ID"], Form=m.group(),
                            Context=s[max(0,m.start()-65):m.end()+65]))
        n = sum(corpus.values())
        pooled.append(dict(Author=group, Tokens=n, Types=len(corpus), TTR=len(corpus)/n))
    pairs, differences = [], []
    for pid in sorted({k[0] for k in docs}):
        a, h = (docs[pid, g] for g in GROUPS)
        if any(a[k] != h[k] for k in ("Software", "Task")):
            raise ValueError(pid)
        pairs.append((a, h))
        differences.append(dict(Pair_ID=pid, Software=a["Software"], Task=a["Task"],
            AI_ID=a["ID"], Human_ID=h["ID"], **{m+"_AI_minus_Human": a[m]-h[m] for m in METRICS}))
    scopes = {"All": pairs}
    for pair in pairs:
        scopes.setdefault(pair[0]["Task"], []).append(pair)
    summary = [summarize(k, p, m) for k, p in scopes.items() for m in METRICS]
    write("summary", summary)
    write("pooled", pooled)
    write("documents", list(docs.values()))
    write("paired_differences", differences)
    write("vs_code_forms", terms)
    write("vs_code_contexts", contexts)
    write("word_counts", freq)
    contributions = []
    for t in sorted(set(repeats["AI"]) | set(repeats["Human"])):
        a, h = (repeats[g][t]/len(pairs) for g in GROUPS)
        contributions.append(dict(Word=t, AI_extra_per50=a, Human_extra_per50=h, Difference=a-h))
    assert math.isclose(sum(r["Difference"] for r in contributions),
                        50*stats.mean(h["MATTR50"]-a["MATTR50"] for a, h in pairs))
    write("repetitions50", sorted(contributions, key=lambda r: -r["Difference"]))
    print(f"{len(pairs)} pairs processed. Results in {OUT}")


if __name__ == "__main__":
    main()
