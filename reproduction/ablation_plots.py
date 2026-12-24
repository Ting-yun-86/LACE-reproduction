"""Matplotlib figures for the saved selector ablation. All data are local."""
from pathlib import Path
import argparse
import json
import os
import sys
import csv

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".local-tools"/"mpl"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager as fm,ticker
from matplotlib.lines import Line2D
import numpy as np

INK="#142F42"
MUTED="#445F72"
LIGHT="#D9E4EA"
TEAL="#007565"
BLUE="#1B57A5"
ORANGE="#B15309"
PLUM="#863B82"
GRAY="#566876"
RED="#A83C38"
STYLES={
    "rank_milp":("排名 MILP",BLUE,"o","-",7.2),
    "favg":("平均罚分优化",TEAL,"D",(0,(5,2)),8.6),
    "greedy_rank":("排名贪心",ORANGE,"s",(0,(2,2)),11),
    "top_mean":("平均排名前 10",PLUM,"^",(0,(5,2,1,2)),8.8),
    "random":("随机选择期望",GRAY,"x",(0,(2.5,1.75)),8.5)}
TAGS=list(STYLES)
PAINT=["greedy_rank","top_mean","favg","random","rank_milp"]
for fname in ("msyh.ttc","msyhbd.ttc"):
    target=Path("C:/Windows/Fonts")/fname
    if target.exists():
        fm.fontManager.addfont(str(target))
family=fm.FontProperties(fname="C:/Windows/Fonts/msyh.ttc").get_name() if Path("C:/Windows/Fonts/msyh.ttc").exists() else "Noto Sans CJK SC"
plt.rcParams.update({"font.family":[family,"DejaVu Sans"],"font.size":11.5,"text.color":INK,
    "axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED,"axes.unicode_minus":False,
    "svg.fonttype":"path","svg.hashsalt":"lace-comparison","axes.spines.top":False,"axes.spines.left":False,
    "axes.spines.right":False,"axes.edgecolor":LIGHT,"axes.linewidth":.8,"savefig.facecolor":"white"})


def read(folder,name):
    with (folder/"tables"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def export(fig,folder,stem,vector=True):
    dest=folder/"figures"
    dest.mkdir(exist_ok=True,parents=True)
    fig.savefig(dest/(stem+".png"),dpi=185)
    if vector:
        fig.savefig(dest/(stem+".svg"),metadata={"Date":None})
    plt.close(fig)


def page(n,title,subtitle,stamp,aspect=7.55):
    f=plt.figure(figsize=(13.6,aspect))
    f.text(.055,.942,"LACE    /    AIRCRAFT LANDING                                        "+n,
           color=TEAL,fontweight="bold",fontsize=11)
    f.text(.947,.942,stamp,ha="right",color=MUTED,fontsize=10.5)
    f.text(.054,.852,title,fontsize=22.5,fontweight="bold")
    f.text(.055,.794,subtitle,fontsize=11.7,color=MUTED)
    f.add_artist(Line2D([.055,.945],[.76,.76],transform=f.transFigure,color=LIGHT,lw=.9))
    return f


def style(tag):
    name,c,m,ls,sz=STYLES[tag]
    return dict(color=c,marker=m,markerfacecolor=c if tag in ("rank_milp","top_mean") else "white",
                markersize=sz,markeredgecolor=c if tag!="rank_milp" else "white",
                markeredgewidth=1.6 if tag!="rank_milp" else 1.25,ls=ls,
                lw=2.6 if tag=="rank_milp" else 2.05)


def axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=LIGHT,lw=.8)
    ax.tick_params(length=0,pad=8)


def easy_line(ax,t,y,tag):
    return ax.plot(t,y,**style(tag),label=STYLES[tag][0],zorder=4+PAINT.index(tag))[0]


def legend(f,small=False):
    names=[STYLES[t][0] for t in TAGS]
    if small:
        names[3]="平均排名前 k"
    f.legend(handles=[Line2D([],[],**style(t)) for t in TAGS],
             labels=names,frameon=False,ncol=5,fontsize=11.2,handlelength=2.6,
             columnspacing=2.15,loc="center",bbox_to_anchor=(.5,.705))


def note(f,text):
    f.text(.055,.046,text,fontsize=10.3,color=MUTED)


def values(rows,mode,seed,field):
    return {tag:np.array([float(r[field]) for r in sorted(rows,key=lambda x:int(x["iteration"]))
        if r["mode"]==mode and r["seed"]==str(seed) and r["rule"]==tag]) for tag in TAGS}


def end_y(raw,lo,hi,gap):
    # One endpoint label per rule, including exact ties.
    order=sorted(range(len(raw)),key=lambda i:(-raw[i],i))
    out=np.array(raw,dtype=float)
    last=hi+gap
    for i in order:
        out[i]=min(last-gap,raw[i])
        last=out[i]
    last=lo-gap
    for i in reversed(order):
        out[i]=max(out[i],last+gap)
        last=out[i]
    return out


def comparison(folder,data,mode,seed):
    path=mode=="rolling"
    cap="各自保留成员的 6 轮测试 CPI" if path else "固定原始候选池的逐轮测试 CPI"
    what=("各组从相同的 10 个初始算法出发。每轮保留各自的 10 个成员，再加入相同的 10 个新候选。" if path else
          "每轮都从原实验的 20 个候选中重新选择 10 个。每个点只衡量当轮选择的影响，不把结果传给下一轮。")
    fig=page("01    逐轮回放" if path else "02    同池对照",cap,what,
             f"15 个测试实例      /      求解种子 {seed}")
    legend(fig)
    ys=values(data,mode,seed,"test_cpi")
    assert all(len(v)==7 for v in ys.values())
    start=ys["rank_milp"][0]
    X=np.arange(7)
    ax=fig.add_axes([.102,.193,.595,.434])
    axis(ax)
    low,high=2400,3300
    assert all(v.min()>low and v.max()<high for v in ys.values())
    ax.set_xlim(-.19,6.17)
    ax.set_ylim(low,high)
    ax.set_xticks(X)
    ax.set_yticks(np.arange(2400,3301,150))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("进化轮次",labelpad=11)
    ax.set_ylabel("测试 CPI     越低越好",labelpad=14)
    for tag in PAINT:
        easy_line(ax,X,ys[tag],tag)
    ax.annotate(f"{start:,.2f}",(0,start),xytext=(0,15),textcoords="offset points",
        ha="center",color=INK,fontsize=10.8,fontweight="bold",
        bbox=dict(boxstyle="round,pad=.15",fc="white",ec="none"))
    endpoints=np.array([ys[tag][-1] for tag in TAGS])
    Y=end_y(endpoints,low+24,high-15,111)
    for j,tag in enumerate(TAGS):
        label,color,marker,_,_=STYLES[tag]
        ax.plot([6.08,6.41,6.52],[endpoints[j],Y[j],Y[j]],color=color,alpha=.74,lw=1.08,clip_on=False)
        ax.text(6.66,Y[j],label,va="center",color=color,fontsize=11.15,clip_on=False,
                fontweight="bold" if j==0 else "normal")
        ax.text(8.78,Y[j],f"{endpoints[j]:,.3f}",ha="right",va="center",color=color,
                fontweight="bold",fontsize=11.25,clip_on=False)
    note(fig,("第 0 轮为初始组合。各成员每例 10 秒。末轮排名 MILP 与排名贪心重合，随机曲线为精确期望。" if path else
              "第 0 轮为初始组合。末轮排名 MILP、排名贪心与平均排名前 10 的选择完全一致。随机曲线为全部 184,756 个子集的均值。"))
    suffix="" if seed==42 else f"_{seed}"
    export(fig,folder,"cpi_"+mode+suffix,seed==42)


def results(folder,data,seed):
    f=page("03    质量与达标率","五种选择规则的末轮测试表现",
           "按各自保留成员的路径回放。平均得分衡量与参考罚分的接近程度，达标率统计归一化得分至少为 0.99 的实例比例。",
           f"15 个测试实例      /      求解种子 {seed}",7.0)
    marks=[("test_avg_score","平均得分",.85,1.,[.85,.90,.95,1.]),
           ("test_survival","99% 达标率",.50,.85,[.50,.60,.70,.80])]
    for i,(field,label,lo,hi,ticks) in enumerate(marks):
        x0=.214+i*.411
        f.text(x0,.682,label,fontsize=14.1,fontweight="bold")
        a=f.add_axes([x0,.216,.32,.419])
        a.set_xlim(lo,hi)
        a.set_ylim(-.65,4.65)
        a.set_axisbelow(True)
        a.set_xticks(ticks,labels=[f"{t:.2f}" if not i else f"{100*t:.0f}%" for t in ticks])
        a.grid(axis="x",color=LIGHT,lw=.8)
        a.set_yticks(range(5),labels=[])
        a.tick_params(length=0,pad=8)
        ys=values(data,"rolling",seed,field)
        base=ys["rank_milp"][-1]
        a.axvline(base,ls=(0,(3,3)),color=BLUE,lw=1.2,alpha=.75)
        for j,tag in enumerate(TAGS):
            y=4-j
            point=ys[tag][-1]
            name,c,_,_,_=STYLES[tag]
            a.axhline(y,color="#E6EDF0",lw=.7,zorder=0)
            if i==0:
                a.text(lo-.015,y,name,color=c,ha="right",va="center",fontsize=12,
                       fontweight="bold" if j==0 else "normal",clip_on=False)
            a.plot(point,y,**style(tag))
            number=f"{point:.4f}" if i==0 else f"{point:.2%}"
            a.annotate(number,(point,y),xytext=(14,0),textcoords="offset points",va="center",
                       color=c,fontsize=11.6,fontweight="bold",clip_on=False,
                       bbox=dict(fc="white",ec="none",pad=.25))
    note(f,"分值和比例均越高越好。蓝色竖虚线标记排名 MILP。随机组显示精确期望。两种罚分均为 0 时记 1，失败记 0。")
    suffix="" if seed==42 else f"_{seed}"
    export(f,folder,"endpoint"+suffix,seed==42)


def sizes(folder):
    means=read(folder,"size_mean")
    uniform=read(folder,"size_random")
    audit=read(folder,"size_audit")+[r for r in read(folder,"selection_audit") if r["mode"]=="matched"]
    fig=page("04    组合规模","从同一候选池保留 1 到 10 个算法，结果如何变化？",
        "在每个原始候选池内分别保留 1 至 10 个算法。各点对 6 个候选池等权平均，未重新进化。",
        "6 个原始候选池      /      求解种子 42",7.4)
    legend(fig,True)
    x=np.arange(1,11)
    for i in (0,1):
        x0=.097+i*.477
        fig.text(x0,.59,["开发集平均最佳名次    ↓","测试集平均得分    ↑"][i].replace("↓","  越低越好").replace("↑","  越高越好"),
            fontsize=13.3,fontweight="bold")
        a=fig.add_axes([x0,.206,.37,.316])
        axis(a)
        a.set_xlim(.6,10.4)
        a.set_xticks(x)
        a.set_xlabel("保留的算法数 k",labelpad=10)
        for tag in PAINT:
            if i==0:
                if tag=="random":
                    y=21/(x+1)
                else:
                    y=np.array([np.mean([float(r["mean_best_rank"]) for r in audit if int(r["k"])==k and r["rule"]==tag]) for k in x])
            elif tag=="random":
                y=np.array([float(r["avg_score"]) for r in uniform if r["seed"]=="42"])
            else:
                y=np.array([float(r["test_avg_score"]) for r in means if r["seed"]=="42" and r["rule"]==tag])
            easy_line(a,x,y,tag)
        if i==0:
            a.set_ylim(.6,11.2)
            a.set_yticks([1,3,5,7,9,11])
        else:
            a.set_ylim(.69,.99)
            a.set_yticks([.7,.75,.8,.85,.90,.95])
            a.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.2f}"))
    note(fig,"排名按各原始池内的 20 个候选计算。随机组最佳名次的期望为 21 / (k + 1)。每个算法各有 10 秒，组合的总名义预算随 k 增加。")
    export(fig,folder,"portfolio_size")


def switches(folder):
    data=read(folder,"switch_contribution")
    rows=[r for r in data if r["seed"]=="42"]
    x=np.arange(1,7)
    phi=np.array([float(r["shapley_cpi"]) for r in rows])
    base=np.array([float(r["only_this_gain"]) for r in rows])
    assert abs(phi.sum()-326.44466667)<.0001
    f=page("05    逐轮贡献","哪一轮改用排名 MILP，对最终测试 CPI 影响最大？",
       "穷举 64 种选择顺序。左图每次只切换一轮，右图用 Shapley 值将完整差额分摊到六轮。正值表示罚分减少。",
       "对照为平均排名前 10      /      求解种子 42",7.25)
    for i,(a,label,subtitle,scale) in enumerate(((base,"只在这一轮使用 MILP","其余五轮均按平均排名选择",725),
                 (phi,"对全部切换顺序取加权平均",f"六轮贡献合计 {phi.sum():.3f} 个 CPI 单位",187))):
        left=.11+.477*i
        f.text(left,.68,label,fontweight="bold",fontsize=14.25)
        f.text(left,.623,subtitle,color=MUTED,fontsize=10.8)
        ax=f.add_axes([left,.196,.31,.38])
        ax.spines["bottom"].set_visible(False)
        ax.set_axisbelow(True)
        ax.axvline(0,c=LIGHT,lw=1.1)
        ax.set_ylim(.32,6.68)
        ax.set_yticks(x,labels=[f"第 {j} 轮" for j in x])
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.tick_params(length=0,pad=9)
        ax.set_xlim(-1,scale)
        colors=[ORANGE if v<0 else (TEAL if j==4 else BLUE) for j,v in enumerate(a)]
        ax.barh(x,a,color=colors,height=.54)
        for j,v in enumerate(a):
            ax.annotate(f"{v:,.3f}",(max(0,v),j+1),xytext=(7,0),textcoords="offset points",
                        va="center",color=colors[j],fontweight="bold",fontsize=10.6)
        f.text(left,.135,"最终测试 CPI 的减少量",color=MUTED,fontsize=10.7)
    note(f,"单轮替换的效果会随其余轮次而改变，不能直接相加。第 5 轮的较大收益与 A54 的保留有关。该诊断使用了测试结果，不用于选择策略。")
    export(f,folder,"switch_contribution")


def priorities(folder):
    rows=[r for r in read(folder,"permutation_pairs") if r["seed"]=="42" and r["iteration"]=="6"]
    f=page("06    并列顺序","改变并列排序后，排名 MILP 的优势是否稳定？",
        "256 组随机顺序。每组为 70 个候选分配共同优先次序，在相同次序下回放各方法，比较第 6 轮的测试结果。",
        "每组均按开发集选择      /      求解种子 42",7.55)
    colors=[BLUE,"#DAE5EB",ORANGE]
    names=["排名 MILP 更好","两者相同","对照方法更好"]
    for i,(c,n) in enumerate(zip(colors,names)):
        left=.21+i*.21
        f.add_artist(plt.Rectangle((left,.689),.018,.021,transform=f.transFigure,color=c,ec="none"))
        f.text(left+.026,.698,n,va="center",fontsize=10.9)
    for i,tag in enumerate(("top_mean","greedy_rank")):
        l=.153+i*.457
        f.text(l,.597,"对照为"+STYLES[tag][0],fontsize=14,fontweight="bold")
        a=f.add_axes([l,.228,.317,.313])
        a.set_xlim(0,256)
        a.set_ylim(-.58,2.58)
        a.set_axisbelow(True)
        a.set_yticks([2,1,0],labels=["CPI","平均得分","99% 达标率"])
        a.tick_params(length=0,pad=8)
        a.set_xticks([0,64,128,192,256],labels=["0","25%","50%","75%","100%"])
        for row,metric in enumerate(("cpi","avg_score","survival")):
            v=next(r for r in rows if r["vs"]==tag and r["metric"]==metric)
            start=0
            for j,key in enumerate(("rank_better","tied","other_better")):
                n=int(v[key])
                a.barh(2-row,n,height=.56,left=start,color=colors[j],linewidth=0)
                if n:
                    a.text(start+n/2,2-row,str(n),ha="center",va="center",
                        color="white" if j!=1 else INK,fontsize=10.6 if n>=20 else 9.4,fontweight="bold")
                start+=n
            assert start==256
    note(f,"条内数字为次数。随机化会同时改变同分时的优先级及多解时的求解器选择。这些是排序敏感性试验，不能当作 256 次独立进化。")
    export(f,folder,"ordering")


def dev_quality(folder,data):
    f=page("07    开发集","排名目标与可行覆盖率在开发集上的变化",
        "左图按每组当轮的候选池计算名次。右图统计 34 个实例中有可行解的个数。第 0 轮共解出 30 例。",
        "逐轮保留成员      /      34 个开发实例",7.5)
    audit=read(folder,"selection_audit")
    legend(f)
    for i in (0,1):
        left=.101+.466*i
        f.text(left,.59,["平均最佳名次    越低越好","组合覆盖数    越高越好"][i],fontsize=13.3,fontweight="bold")
        a=f.add_axes([left,.205,.373,.326])
        axis(a)
        for tag in PAINT:
            if i==0:
                X=np.arange(1,7)
                y=[21/11]*6 if tag=="random" else [float(r["mean_best_rank"]) for r in audit if r["mode"]=="rolling" and r["rule"]==tag]
            else:
                X=np.arange(7)
                y=values(data,"rolling",42,"dev_coverage")[tag]*34
            easy_line(a,X,y,tag)
        a.set_xlim(X[0]-.19,6.2)
        a.set_xlabel("进化轮次",labelpad=10)
        a.set_xticks(X)
        if i==0:
            a.set_ylim(.94,2.0)
            a.set_yticks([1,1.2,1.4,1.6,1.8,2])
        else:
            a.set_ylim(29.6,34.5)
            a.set_yticks(range(30,35))
    note(f,"排名 MILP 与排名贪心六轮均达到平均名次 1。平均排名组第 1 轮漏解 2 例。随机组的覆盖数为期望值，名次期望为 21 / 11。")
    export(f,folder,"development")


def batch_priority(folder):
    """Paired differences use the same shuffled key for all methods in a draw."""
    f=page("08    候选顺序","改变同分时的优先顺序，会怎样影响 MILP 的收益？",
        "横轴为对照组 CPI 减去排名 MILP 的 CPI。正数表示 MILP 罚分更低。每种处理共 256 组配对。",
        "第 6 轮      /      求解种子 42",8.25)
    rows={(r["vs"],r["priority"]):r for r in read(folder,"priority_pairs") if r["seed"]=="42"}
    names=[("older_first","较早批次优先"),("newer_first","较晚批次优先"),
           ("mixed","跨批次混排"),("midrank","混排并用平均名次")]
    a=f.add_axes([.214,.188,.486,.514])
    a.set_xlim(-410,545)
    a.set_ylim(-.56,9.5)
    a.set_xticks([-400,-200,0,200,400])
    a.set_yticks([])
    a.tick_params(axis="x",length=0,labelsize=10.4,pad=6)
    a.grid(axis="x",color=LIGHT,linewidth=.8)
    a.axvline(0,color=MUTED,linewidth=1.1)
    trans=a.get_yaxis_transform()
    def label(x,y,content,color=INK,align="left",weight="normal",size=11):
        a.text(x,y,content,color=color,ha=align,va="center",weight=weight,
               transform=trans,clip_on=False,fontsize=size)
    for top,tag,color in ((8,"top_mean",BLUE),(3,"greedy_rank",TEAL)):
        label(-.325,top+1,"对照组    /    "+STYLES[tag][0],color,weight="bold",size=12.8)
        label(1.127,top+1,"中位数",MUTED,"right","bold",10.5)
        label(1.36,top+1,"胜     /     平     /     负",MUTED,"center","bold",10.5)
        for j,(arm,name) in enumerate(names):
            r=rows[tag,arm]
            y=top-j
            lo,med,hi=[float(r[k]) for k in ("q05","median_gain","q95")]
            assert -410<lo<=med<=hi<545
            label(-.325,y,name,MUTED)
            a.plot([lo,hi],[y,y],color=color,linewidth=2.4,alpha=.75,solid_capstyle="round")
            a.scatter([lo,hi],[y,y],marker="|",s=68,linewidth=1.6,color=color,zorder=4)
            a.scatter([med],[y],s=80,color=color,edgecolor="white",linewidth=1.2,zorder=5)
            label(1.127,y,f"{med:,.3f}",color,"right","bold",11.3)
            for x,field in zip((1.248,1.36,1.472),("rank_better","tied","other_better")):
                label(x,y,r[field],INK,"center")
    note(f,"圆点为配对差值的中位数，线段为第 5 至第 95 百分位。各组共享同一批候选和优先数。胜、平、负从排名 MILP 的角度统计。")
    export(f,folder,"batch_priority")


def render(folder,seeds):
    curves=read(folder,"curves")
    for seed in seeds:
        for mode in ("rolling","matched"):
            comparison(folder,curves,mode,seed)
        results(folder,curves,seed)
    sizes(folder)
    switches(folder)
    priorities(folder)
    dev_quality(folder,curves)
    batch_priority(folder)
    print("Figures written for",seeds)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    args=parser.parse_args()
    render(args.folder,args.seeds)
