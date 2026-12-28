from pathlib import Path
import csv
import numpy as np
from collections import defaultdict
R=Path(__file__).resolve().parent
O=R/"style_distance_results"
O.mkdir(exist_ok=True)
def read(file):
    with (R/file).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(name,rows):
    with (O/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
blocks=dict(lexical=["MATTR50"],density=["Density"],frequency="MeanZipf AtLeast5 Letters Long7".split(),
    syntax="PROPN VERB AUX ADV ADP DET PRON SCONJ".split(),phrasal=["Validated"],negation=["Core"],
    sentence_length="Mean Median Le10 Gt20".split(),readability="FRE FKGL CLI".split())
allpos="NOUN PROPN VERB AUX ADJ ADV ADP DET PRON CCONJ SCONJ PART INTJ X".split()
src={}
for b in blocks:
    rows=[r for r in read(b+"_results/documents.csv") if (b!="sentence_length" or r["Scope"]=="Reviewed") and (b!="frequency" or r["View"]=="Content_no_PROPN")]
    src[b]={(r["Author"],r["Pair_ID"]):r for r in rows}
    assert len(rows)==len(src[b])==40
pids=sorted(p for g,p in src["density"] if g=="AI")
keys=[(g,p) for g in ("AI","Human") for p in pids]
meta=[{k:src["density"][key][k] for k in ("ID","Author","Pair_ID","Software","Task")} for key in keys]
assert len(pids)==20
for b in blocks:
    for key,r in zip(keys,meta):
        assert all(src[b][key][k]==v for k,v in r.items()),(b,key)
for a,h in zip(meta[:20],meta[20:]):
    assert a["Task"]==h["Task"] and a["Software"]==h["Software"]
def matrix(bs,idx=None):
    keys2=keys if idx is None else [keys[i] for i in list(idx)+[i+20 for i in idx]]
    x=np.array([[float(src[b][key][m]) for b in bs for m in bs[b]] for key in keys2])
    sd=x.std(0,ddof=1)
    assert (sd>0).all()
    z=(x-x.mean(0))/sd
    w=np.array([1/(len(bs)*len(bs[b])) for b in bs for m in bs[b]])
    assert np.isclose(w.sum(),1)
    return x,z,w
def dist(d,w):return np.sqrt((d**2)@w)
def perm(d,w):
    # One sign held fixed because reversing all signs gives the same distance.
    n=len(d)
    count=0
    obs=(d.sum(0)**2)@w
    for i in range(0,2**(n-1),8192):
        rows=np.arange(i,min(i+8192,2**(n-1)))[:,None]
        signs=1.-2.*((rows>>np.arange(n))&1)
        score=((signs@d)**2)@w
        count+=int(np.sum(score>=obs-1e-9))
    return count*2,2**n
x,z,w=matrix(blocks)
d=z[:20]-z[20:]
D=dist(d.mean(0),w)
labs=[b+"_"+m for b in blocks for m in blocks[b]]
assert len(labs)==23
for file,values in [('raw',x),('standardized',z)]:
    save(file,[dict(**r,**dict(zip(labs,v))) for r,v in zip(meta,values)])
features=[]
dims=[]
pairs=[dict(Pair_ID=r["Pair_ID"],Software=r["Software"],Task=r["Task"],Distance=dist(v,w)) for r,v in zip(meta,d)]
j=0
for b,ms in blocks.items():
    sub=d[:,j:j+len(ms)]
    gap=np.sqrt(np.mean(sub.mean(0)**2))
    dims.append(dict(Domain=b,Features=len(ms),Distance=gap,SharePct=100*gap**2/(len(blocks)*D**2)))
    for r,val in zip(pairs,np.sqrt((sub**2).mean(1))):r[b]=val
    for m in ms:
        features.append(dict(Domain=b,Metric=m,AI=x[:20,j].mean(),Human=x[20:,j].mean(),SD40=x[:,j].std(ddof=1),Zgap=d[:,j].mean(),Weight=w[j],SharePct=100*d[:,j].mean()**2*w[j]/D**2))
        j+=1
assert np.isclose(sum(r['SharePct'] for r in dims),100)
save('features',features)
save('domains',sorted(dims,key=lambda r:-r["Distance"]))
save('pairs',sorted(pairs,key=lambda r:-r["Distance"]))
groups=defaultdict(list)
tasks=defaultdict(list)
for i,r in enumerate(meta[:20]):
    groups[r['Software']].append(i)
    tasks[r['Task']].append(i)
def stats(name,idx):
    v=d[idx]
    pd=dist(v,w)
    return dict(Scope=name,N=len(idx),Centroid=dist(v.mean(0),w),PairMean=pd.mean(),PairMedian=np.median(pd),PairMin=pd.min(),PairMax=pd.max())
save("summary",[stats("Overall",list(range(20)))]+[stats(t,idx) for t,idx in tasks.items()])
tests=[]
for name,diff in [('Pairs',d),('Software',np.array([d[idx].sum(0) for idx in groups.values()]))]:
    hits,total=perm(diff,w)
    tests.append(dict(Unit=name,Blocks=len(diff),AtLeastObserved=hits,Assignments=total,ReferenceP=hits/total))
save("permutations",tests)
checks=[]
def check(name,bs,idx=None):
    _,zs,ws=matrix(bs,idx)
    a,h=np.split(zs,2)
    checks.append(dict(Scenario=name,Pairs=len(a),Domains=len(bs),Features=len(ws),Distance=dist((a-h).mean(0),ws)))
check("Main",blocks)
for b in blocks:check("Omit_"+b,{k:v for k,v in blocks.items() if k!=b})
check("POS14",dict(blocks,syntax=allpos))
check("POS2",dict(blocks,syntax=["VERB","PRON"]))
check("Reduced",dict(blocks,frequency=["MeanZipf"],sentence_length=["Mean"],readability=["FRE"]))
for g,idx in groups.items():check("Exclude_"+g,blocks,[i for i in range(20) if i not in idx])
for i,p in enumerate(pids):check("Exclude_"+p,blocks,[j for j in range(20) if j!=i])
save("sensitivity",checks)
# Descriptive reference using the same standardized space.
ref=[]
for label,ids in [('AI',range(20)),('Human',range(20,40))]:
    ds=[dist(z[i]-z[j],w) for i in ids for j in ids if i<j]
    ref.append(dict(Group=label,Comparisons=len(ds),Mean=np.mean(ds),Median=np.median(ds)))
save("within",ref)
assert np.allclose(z.std(0,ddof=1),1) and np.allclose(z.mean(0),0)
for r in pairs:
    assert np.isclose(r["Distance"]**2,sum(r[b]**2 for b in blocks)/8)
assert np.isclose(D**2,sum(f["Weight"]*((f["AI"]-f["Human"])/f["SD40"])**2 for f in features))
assert np.isclose(D**2+np.mean(dist(d-d.mean(0),w)**2),np.mean(dist(d,w)**2))

