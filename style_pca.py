from pathlib import Path
import csv, numpy as np
root=Path(__file__).resolve().parent
folder=root/"style_distance_results"
out=folder/"pca"
out.mkdir(exist_ok=True)
def read(name):
    with (folder/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
rows,features=read("standardized"),read("features")
keys=[r["Domain"]+"_"+r["Metric"] for r in features]
weights=np.array([float(r["Weight"]) for r in features])
Z=np.array([[float(r[k]) for k in keys] for r in rows])
assert Z.shape==(40,23) and np.allclose(Z.std(0,ddof=1),1) and np.allclose(Z.mean(0),0)
assert all(np.isclose(sum(float(f['Weight']) for f in features if f['Domain']==b),.125) for b in set(f['Domain'] for f in features))
X=(Z-Z.mean(0))*np.sqrt(weights)
U,s,V=np.linalg.svd(X,full_matrices=False)
for j in range(len(s)):
    if V[j,keys.index('sentence_length_Le10') if j==0 else keys.index('readability_CLI') if j==1 else np.argmax(abs(V[j]))]<0:V[j]*=-1
scores=X@V.T
ratios=s**2/(s@s)
corr=np.corrcoef(Z.T,scores.T)[:23,23:]
idx={(r["Author"],r["Pair_ID"]):i for i,r in enumerate(rows)}
pairs=sorted(read("pairs"),key=lambda r:r["Pair_ID"])
a,h=[np.array([idx[g,p["Pair_ID"]] for p in pairs]) for g in ["AI","Human"]]
diff=scores[a]-scores[h]
gap=diff.mean(0)
D=np.linalg.norm(gap)
assert np.allclose(np.linalg.norm(diff,axis=1),[float(r["Distance"]) for r in pairs]) and np.isclose(D,float(read("summary")[0]["Centroid"]))
assert np.allclose(scores@V,X)
pc=["PC"+str(i+1) for i in range(len(s))]
save("scores",[dict({k:r[k] for k in ["ID","Pair_ID","Author","Software","Task"]},**dict(zip(pc,t))) for r,t in zip(rows,scores)])
save("components",[dict(Component=c,Variance=s[j]**2/39,Proportion=ratios[j],Cumulative=ratios[:j+1].sum(),AI=scores[a,j].mean(),Human=scores[h,j].mean(),SquaredGapShare=(gap[j]/D)**2) for j,c in enumerate(pc)])
save("loadings",[dict(Feature=k,Weight=weights[i],PC1_r=corr[i,0],PC2_r=corr[i,1],**dict(zip(pc,V[:,i]))) for i,k in enumerate(keys)])
save("projection",[dict(Pair_ID=p["Pair_ID"],Full=p["Distance"],Projected=np.linalg.norm(t[:2]),DeltaPC1=t[0],DeltaPC2=t[1]) for p,t in zip(pairs,diff)])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"svg.fonttype":"path","axes.unicode_minus":True})
ink="#162D43"
gray="#506477"
blue="#006CAC"
orange="#C45219"
groups=[(a,blue,"o","AI"),(h,orange,"^","Human")]
def base(ax):
    ax.set(xlim=(-2.33,1.42),ylim=(-1.30,1.10))
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-2,1.1,.5))
    ax.set_yticks(np.arange(-1,1.1,.5))
    ax.set_axisbelow(True)
    ax.grid(color="#E4EAF0",lw=.75)
    ax.axhline(0,lw=1,color="#9EAEBA",ls="--")
    ax.axvline(0,lw=1,color="#9EAEBA",ls="--")
    ax.tick_params(colors=gray,length=0,pad=7)
    for sp in ax.spines.values():sp.set_visible(False)
def show(fig,name):
    for ext in ("svg","png"):fig.savefig(out/(name+"."+ext),dpi=320,facecolor="white")
    plt.close(fig)
def points(ax,ix,panel=False):
    for ii,col,m,g in groups:
        u=ii[ix]
        ax.scatter(*scores[u,:2].T,s=88 if m=="o" else 117,color=col,marker=m,edgecolors="white",linewidths=1,zorder=4)
def legend(fig,center):
    handles=[Line2D([],[],ls="",marker=m,color=c,ms=9,label=g) for _,c,m,g in groups]
    if center:handles.append(Line2D([],[],ls="",marker="D",markerfacecolor="white",markeredgewidth=2,color=ink,ms=8,label="Group centroid"))
    else:handles.append(Line2D([],[],lw=1.5,color="#90a2b0",label="Matched pair"))
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.97,.978),frameon=False,ncol=3,labelcolor=ink,columnspacing=1.1,handletextpad=.4)
xl=f"PC1  ({ratios[0]:.2%})"
yl=f"PC2  ({ratios[1]:.2%})"
fig=plt.figure(figsize=(11,8.1))
fig.text(.055,.925,"Writing style in software manuals",color=ink,size=19,weight="bold")
fig.text(.055,.88,f"Weighted PCA   /   40 manuals   /   23 features   /   {sum(ratios[:2]):.2%} of variance shown",color=gray,size=11)
legend(fig,True)
ax=fig.add_axes([.095,.12,.87,.72])
base(ax)
points(ax,np.arange(20))
centers=[scores[ii,:2].mean(0) for ii,*_ in groups]
ax.plot(*np.array(centers).T,color=ink,ls=":",lw=1.6,zorder=2)
for xy,(_,col,m,g) in zip(centers,groups):
    ax.scatter(*xy,marker="D",s=134,facecolors="white",edgecolors=col,linewidths=2.6,zorder=5)
for i,xy in [(h[17],(10,0)),(a[17],(10,-5)),(h[9],(10,0)),(a[2],(10,0))]:
    ax.annotate(rows[i]["ID"],scores[i,:2],xytext=xy,textcoords="offset points",va="center",color=gray,fontsize=10)
ax.set_xlabel(xl,labelpad=10,color=ink,weight="bold")
ax.set_ylabel(yl,labelpad=9,color=ink,weight="bold")
show(fig,"PCA_overview")
fig,axes=plt.subplots(2,2,figsize=(14,10))
fig.subplots_adjust(left=.075,right=.98,top=.85,bottom=.095,wspace=.15,hspace=.24)
fig.text(.05,.933,"Matched manuals by task",color=ink,size=21,weight="bold")
fig.text(.05,.89,"Same PCA and axis scales in all panels. Numbers identify pairs P001–P020.",color=gray,size=12)
legend(fig,False)
for ax,task in zip(axes.flat,dict.fromkeys(p["Task"] for p in pairs)):
    base(ax)
    ax.set_title(task,color=ink,loc="left",pad=10,weight="bold")
    ix=np.array([j for j,p in enumerate(pairs) if p["Task"]==task])
    for j in ix:
        ax.plot(*scores[[h[j],a[j]],:2].T,lw=1.4,color="#9EAEBB",zorder=2)
        for i,sgn in [(a[j],1),(h[j],-1)]:
            offset={a[8]:(-9,0),a[4]:(9,0),a[5]:(9,0),a[12]:(9,7),a[14]:(7,6),a[10]:(9,0),h[10]:(-9,0),h[12]:(8,-4),h[16]:(-9,0),h[19]:(-9,0),h[6]:(-9,0)}.get(i,(sgn*9,0))
            offset={a[11]:(8,8),a[14]:(8,-8),a[18]:(-8,-9),a[16]:(9,2),a[8]:(8,0)}.get(i,offset)
            ax.annotate(f"{j+1:02}",scores[i,:2],xytext=offset,textcoords="offset points",ha="left" if offset[0]>0 else "right",va="center",color=ink,weight="bold",fontsize=9,zorder=6,path_effects=[pe.withStroke(linewidth=3,foreground="white")])
    points(ax,ix,True)
fig.supxlabel(xl,y=.034,color=ink,weight="bold")
fig.supylabel(yl,x=.016,color=ink,weight="bold")
show(fig,"PCA_pairs")

