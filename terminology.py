"""Matched concept audit for the two supplied CSVs. Python 3.9+, standard library."""
import csv
import re
import hashlib
from math import comb
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "terminology_results"
OUT.mkdir(exist_ok=True)
# One focal concept per pair. Each regex has word boundaries unless noted.
vs = ("VS Code / 編輯器名稱", "visual studio code|vs code|vscode")
rules = [
    ("Blender installer / 安裝程式", "installer|setup program"),
    ("REAPER license / 授權", "licen[sc]es?|permits?"),
    vs,
    ("Zotero Connector / 瀏覽器連接器", "(?:zotero )?connector|browser extension"),
    ("Inkscape installer / 安裝程式", "installer|setup program"),
    ("Audacity Preferences / 偏好設定介面", "preferences(?: dialog)?"),
    ("Blender Preferences / 偏好設定介面", "preferences(?: window| editor)?"),
    ("REAPER audio system / 音訊系統", "audio system|audio backend"),
    ("GIMP interface language / 介面語言", "(?:interface )?languages?|locale"),
    ("OBS Sources area / 來源區", "sources (?:panel|list|box|dock)"),
    ("Curve control point / 曲線控制點", "(?:(?:curve|control) )?points?"),
    ("Virtual MIDI keyboard / 虛擬鍵盤", "virtual (?:midi ?)?keyboard"),
    vs,
    ("Bibliography / 書目", "bibliograph(?:y|ies)|reference lists?|works cited"),
    ("Gradient stop / 漸層色標", "(?:(?:gradient|color) )?stops?"),
    vs,
    ("Audio device / 音訊裝置", "(?:audio|sound) devices?"),
    ("Zotero data directory / 資料目錄", "folders?|director(?:y|ies)"),
    ("Reported defect / 回報的缺陷", "(?:bug|issue|problem|error|defect)s?"),
    ("JPEG format / 影像格式", "jpeg|jpg"),
]
# One-based hit numbers, after normalization. A missing reference is excluded.
keep = {
    "A006": {3, 5}, "A007": {3, 4, 5, 7}, "H007": {1, 2, 6, 20},
    "A018": {5, 7, 10, 12, 13, 17}, "H018": {1, 2, 3, 5},
}
skip = {
    "A002": ({1, 6}, "agreement or key"),
    "A009": ({3, 6}, "version or OS language"),
    "H009": ({2, 8, 10, 13, 14, 15, 16}, "OS language, UI label or variable"),
    "A011": ({22, 23, 24}, "bevel profile"), "H011": ({9}, "verb"),
    "A015": ({11}, "index label"),
    "A017": ({1, 2}, "error string"), "H017": ({1, 4, 7}, "error string"),
    "A019": ({4,8,10,20,21,22,23,26,28,33,34,35,36}, "report or UI field"),
    "H019": ({6,7,8,9,10,11,12,16,17,20,21,25,26,29,31}, "symptom, report or UI field"),
    "A020": ({1,2}, "filename suffix"),
}
repairs = {"H008": ("CommentAudio System", "Comment Audio System"),
           "H012": ("theVirtual Keyboard", "the Virtual Keyboard")}


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 8) if isinstance(v, float) else v for k,v in row.items()})


def read():
    data = {}
    for group, digest in [("AI", "1b384fbd946377f0"), ("Human", "ab47bd3099ea3556")]:
        path = ROOT / "ai_human_manual_corpora" / (group + " subcorpus.csv")
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(digest):
            raise ValueError(f"{path} changed. Review hit numbers and exclusions before reuse.")
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                assert r["Author"] == group
                data[r["ID"]] = r
    assert len(data) == 40
    return data


def audit(row, pattern, meta, log):
    key = row["ID"]
    s = " ".join(row["Text"].split())
    if key in repairs:
        s = s.replace(*repairs[key])
    counts = Counter()
    for i,m in enumerate(re.finditer(r"\b(?:" + pattern + r")\b", s, re.I), 1):
        form = m.group().lower().replace("midikeyboard", "midi keyboard")
        form = re.sub(r"bibliographies$", "bibliography", form)
        form = re.sub(r"(point|device|stop|bug|error|issue|problem|language|license|defect)s$", r"\1", form)
        reason = ""
        if key in keep and i not in keep[key]:
            reason = "other location or UI label" if key.endswith("018") else "setting or personal preference"
        if key in skip and i in skip[key][0]:
            reason = skip[key][1]
        if not reason:
            counts[form] += 1
        log.append(dict(**meta, ID=key, Hit=i, Match=m.group(), Form=form,
                        Included=int(not reason), Exclusion=reason,
                        Context=s[max(0,m.start()-65):m.end()+65]))
    return counts


def score(c):
    n = sum(c.values())
    if n < 2:
        return None
    # Probability that two distinct mentions use the same normalized form.
    return sum(k*(k-1) for k in c.values())/(n*(n-1))


def main():
    data = read()
    log, results, summaries, relaxed = [], [], [], []
    for i,(concept, pattern) in enumerate(rules, 1):
        a,h = [data[f"{g}{i:03}"] for g in "AH"]
        meta = {k:a[k] for k in ("Pair_ID","Software","Task")}
        assert all(h[k] == v for k,v in meta.items()) and meta["Pair_ID"] == f"P{i:03}"
        meta["Concept"] = concept
        counts = [audit(r, pattern, meta, log) for r in (a,h)]
        eligible = all(sum(c.values()) >= 2 for c in counts)
        row = dict(**meta, Eligible=int(eligible), Pooled_forms=len(set(counts[0]) | set(counts[1])))
        for group,c in zip(("AI","Human"), counts):
            n = sum(c.values())
            row[group+"_n"] = n
            row[group+"_forms"] = " | ".join(f"{k} ({v})" for k,v in c.most_common())
            row[group+"_dominant"] = max(c.values())/n if n>=2 else None
            row[group+"_agreement"] = score(c)
        results.append(row)
        if eligible:
            # Allow the short product name and elliptical virtual keyboard.
            alt = row.copy()
            if i in (3,12,13,16):
                for g in ("AI","Human"):
                    alt[g+"_agreement"] = alt[g+"_dominant"] = 1.0
            relaxed.append(alt)
    valid = [r for r in results if r["Eligible"]]
    for label, subset in [
        ("All eligible", valid),
        ("Accept VS Code and virtual keyboard abbreviations",relaxed),
        ("At least 3 mentions each", [r for r in valid if min(r["AI_n"],r["Human_n"])>=3]),
        ("Multiple forms across pair", [r for r in valid if r["Pooled_forms"]>1]),
        ("Excluding VS Code", [r for r in valid if r["Software"]!="VS Code"]),
        *[(task,[r for r in valid if r["Task"]==task]) for task in dict.fromkeys(r["Task"] for r in valid)]
    ]:
        for metric in ("agreement","dominant"):
            x,y = [[r[g+"_"+metric] for r in subset] for g in ("AI","Human")]
            u,v = sum(a>b for a,b in zip(x,y)),sum(a<b for a,b in zip(x,y))
            p = min(1,2*sum(comb(u+v,i) for i in range(min(u,v)+1))/2**(u+v))
            summaries.append(dict(Subset=label, Metric=metric, N=len(x), AI=mean(x), Human=mean(y),
                Delta=mean(x)-mean(y), AI_higher=sum(a>b for a,b in zip(x,y)),
                Tied=sum(a==b for a,b in zip(x,y)), Human_higher=sum(a<b for a,b in zip(x,y)),
                Sign_p_two_sided=p if label=="All eligible" else None))
    save("mentions",log)
    save("pairs",results)
    save("summary",summaries)
    save("patterns",[dict(Pair_ID=f"P{i:03}",Concept=c,Pattern=p) for i,(c,p) in enumerate(rules,1)])
    print(len(log), "candidates,",sum(r["Included"] for r in log),"included")


if __name__ == "__main__":
    main()
