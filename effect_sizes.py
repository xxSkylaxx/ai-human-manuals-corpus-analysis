from pathlib import Path
import csv
from statistics import mean, stdev
from collections import defaultdict
from functools import lru_cache

root=Path(__file__).resolve().parent
@lru_cache(None)
def read(path):
    with (root/path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

pos=defaultdict(list)
for t in read("frequency_results/tokens.csv"):
    if t["Primary"]=="1" and t["Status"]=="Matched":
        pos[t["ID"],t["POS"]].append(float(t["Zipf"]))

def data(a,v,s,m):
    pairs=defaultdict(dict)
    if a=="terminology":
        return [(float(r["AI_"+m]),float(r["Human_"+m])) for r in read("terminology_results/pairs.csv") if r["Eligible"]=="1"]
    for r in read(a+"_results/documents.csv"):
        p=r["Pair_ID"]
        if s=="Without_REAPER" and r["Software"].lower()=="reaper":continue
        if s=="Without_P018" and p=="P018":continue
        if s=="Without_P016" and p=="P016":continue
        if s=="Without_troubleshooting" and r["Task"].lower()=="troubleshooting":continue
        if s=="AtLeast5Declaratives" and int(r["VoiceDeclaratives"])<5:continue
        if a=="sentence_length":
            if r["Scope"]!=("Reviewed" if s.startswith("Without") else s):continue
            if s in ("Imperative","Declarative") and int(r["Sentences"])<5:continue
        if a=="frequency":
            if r["View"]!=("Content_no_PROPN" if v in ("ADJ","ADV","NOUN","VERB","Coverage_at_least_95") else v):continue
            if v=="Coverage_at_least_95" and float(r["Coverage"])<.95:continue
            if v in ("ADJ","ADV","NOUN","VERB"):
                z=pos[r["ID"],v]
                if z:pairs[p][r["Author"]]=mean(z)
                continue
        value=r["Per1000" if a=="politeness" else m]
        if value:pairs[p][r["Author"]]=float(value)
    return [(g["AI"],g["Human"]) for g in pairs.values() if len(g)==2]

results=[]
for row in read("significance_tests.csv"):
    key=tuple(row[k] for k in ("Analysis","View","Scope","Metric"))
    values=data(*key)
    assert len(values)==int(row["Pairs"]), (key,len(values))
    for i,g in enumerate(["AI","Human"]):
        assert abs(mean(x[i] for x in values)-float(row[g]))<1e-6,(key,g)
    ds=[x-y for x,y in values]
    assert sum(x>0 for x in ds)==int(row["AI_higher"]) and sum(x<0 for x in ds)==int(row["Human_higher"]),key
    dz=mean(ds)/stdev(ds)
    results.append(dict(**row,Ties=ds.count(0),MeanDiff=mean(ds),SDdiff=stdev(ds),dz=dz,Abs_dz=abs(dz)))
results.sort(key=lambda r:-round(r["Abs_dz"],9))
def rank(rows):
    last=None
    for i,r in enumerate(rows,1):
        value=round(r["Abs_dz"],9)
        if last!=value:rank_no=i
        last=value
        yield dict(Rank=rank_no,**r)
def save(name,rows):
    with (root/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
save("effect_sizes_all.csv",list(rank(results)))
labels={
"lexical":"TTR 詞彙多樣性|MATTR50 移動平均詞彙多樣性",
"terminology":"agreement 術語一致性",
"density":"Density 詞彙密度|Mod100 修飾語總頻率|Excess1000 可能過多的修飾語|Attachment1000 可能錯置的修飾語",
"frequency":"MeanZipf 內容詞平均詞頻|AtLeast5 高頻內容詞比例（Zipf ≥ 5）|Letters 內容詞平均字長",
"syntax":"SVO 全部句子中的明示 SVO|DeclarativeSVO 陳述句中的明示 SVO|Imperative 祈使句比例|ClauseMatch 句型同質性|NOUN 普通名詞|PROPN 專有名詞|VERB 實義動詞|AUX 助動詞|ADJ 形容詞|ADV 副詞|ADP 介詞|DET 限定詞|PRON 代名詞|CCONJ 對等連接詞|SCONJ 從屬連接詞|PART 小品詞|INTJ 感嘆詞|X 其他詞性",
"negation":"Core 明示否定",
"phrasal":"Validated 核實片語動詞",
"pronoun":"First 第一人稱|Second 第二人稱|Third 第三人稱|You 明寫 you",
"sentence_length":"Mean 平均句長|Median 句長中位數|SD 句長標準差",
"voice":"ActiveShare 主動語態比例|PassiveShare 被動語態比例",
"politeness":"Mean1000 明示禮貌標記"}
names={(a,x.split(" ",1)[0]):x.split(" ",1)[1] for a,items in labels.items() for x in items.split("|")}
main=[dict(Item=names[r["Analysis"],r["Metric"]],**r) for r in results
      if (r["Analysis"],r["Metric"]) in names and r["View"] in ("","Content_no_PROPN")
      and r["Scope"] in ("All","All eligible","Reviewed")]
assert len(main)==len(names)
main=list(rank(main))
save("effect_sizes_main.csv",main)
english="""Imperative share|Very frequent content words|Clause-type match probability|Explicit SVO among all sentences|Mean sentence length|Verbs|Auxiliaries|Median sentence length|MATTR 50|Lexical density|Pronouns|Third person|Mean content-word Zipf frequency|Validated phrasal verbs|Explicit you|Adverbs|Determiners|Adpositions|Potentially excessive modifiers|Proper nouns|Content-word length|Active share|Passive share|Sentence length SD|Explicit negation|Subordinating conjunctions|First person|Explicit politeness markers|Second person|Potentially misplaced modifiers|TTR|Particles|Total modifier rate|Other POS|Interjections|Adjectives|Terminological agreement|Explicit SVO among declaratives|Common nouns|Coordinating conjunctions""".split("|")
keys="Imperative AtLeast5 ClauseMatch SVO Mean VERB AUX Median MATTR50 Density PRON Third MeanZipf Validated You ADV DET ADP Excess1000 PROPN Letters ActiveShare PassiveShare SD Core SCONJ First Mean1000 Second Attachment1000 TTR PART Mod100 X INTJ ADJ agreement DeclarativeSVO NOUN CCONJ".split()
en=dict(zip(keys,english))
assert len(en)==len(main)
report="""# 配對效果量排名 | Paired effect sizes

40 項指標包括前次摘要的 26 項和全部 14 類詞性。祈使句、高頻內容詞及句型同質性的標準化差異最大。前兩項分別是 AI 的祈使句較多（72.67% 對 34.22%）和 Human 的高頻內容詞較多（AI 30.22%，Human 40.05%）。

The table covers 26 summary measures and all 14 POS categories. The largest standardized differences involved more imperatives in AI manuals, more high-frequency content words in human manuals and greater clause-type homogeneity in AI manuals.

每對文本取 D = AI − Human，Cohen’s d_z = 平均 D / D 的樣本標準差，按絕對值降序排列。正值表示 AI 篇平均較高，負值表示 Human 較高。效果量計入所有配對，包含差值為零者。p 為未校正雙尾精確符號檢定，排除平手。方向欄為 AI 較高／平手／Human 較高的配對數。

For each pair, D = AI − Human. Cohen’s d_z is mean D divided by the sample SD of D. Ranks use absolute magnitude. Positive values indicate higher AI means. All pairs contribute to d_z. Raw two-sided exact sign tests exclude ties. Counts show AI higher / tied / Human higher.

| 排名 Rank | 指標 Measure | d_z | 較高 Higher | N | 配對方向 Counts | Raw p |
|---:|---|---:|---|---:|---|---:|
"""
for r in main:
    p=float(r["Raw_p"])
    val="<.0001" if p<.0001 else f"{p:.4f}"
    high="AI" if r["dz"]>0 else "Human"
    report+=f'| {r["Rank"]} | {r["Item"]} / {en[r["Metric"]]} | {r["dz"]:+.3f} | {high} | {r["Pairs"]} | {r["AI_higher"]} / {r["Ties"]} / {r["Human_higher"]} | {val} |\n'
report+="""
## 判讀重點 | Interpretation

- 主動與被動比例互補，並列第 22。主動比例的平均差為 7.00 個百分點，11 對 AI 較高、6 對 Human 較高、3 對平手。符號檢定只計方向，對差距大小不敏感，因此中等的標準化差異也可能未達顯著。  
  Active and passive shares are complementary and tie at rank 22. The active-share gap averaged 7.00 percentage points. AI led in 11 pairs, humans in six, with three ties. The sign test considers direction alone, so a moderate standardized difference can coexist with a nonsignificant test.
- 第一人稱及禮貌標記各有 15 和 17 對平手。可供符號檢定比較的資料有限。術語一致性有 19 對，效果量為 +0.165。未達顯著不足以證明等效。  
  First person and politeness had 15 and 17 ties respectively, leaving few informative pairs for sign tests. Terminological agreement had 19 pairs and a small observed effect (+0.165). Nonsignificance cannot establish equivalence.
- 全部句子與僅陳述句的 SVO 排名分別為 4 和 38，顯示句型組成影響解讀。各指標的配對差變異及相關結構不同，排名僅描述本樣本的標準化差異，不能據此推斷寫作品質或相鄰名次有顯著差距。  
  SVO ranked fourth across all sentences and 38th among declaratives. Sentence mix matters. Variability and within-pair correlations differ across measures. Ranks describe this sample and do not establish writing quality or reliable differences between neighboring ranks.

[摘要表 / Summary](effect_sizes_main.csv) · [全部檢定 / All tests](effect_sizes_all.csv) · [程式 / Script](effect_sizes.py)

完整表含替代定義與子樣本，並非 243 個獨立發現。以 Analysis 分組後按 Abs_dz 降序即可查看各主題內排名。  
The full table includes alternative definitions and subsets. Its 243 rows overlap. Group by Analysis and sort by descending Abs_dz for within-topic rankings.
"""
(root/"效果量排名_中英對照.md").write_text(report,encoding="utf-8")
