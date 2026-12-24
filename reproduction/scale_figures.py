"""Draw the observed CPI trajectory and held-out complementarity figures."""
import csv
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local-tools" / "mpl"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm, ticker, patches
from matplotlib.colors import ListedColormap
import numpy as np

BG="#FFFFFF"
NAVY="#162D41"
SLATE="#465F70"
GRID="#DCE5EA"
BLUE="#235AAF"
GREEN="#00796C"
GOLD="#BB590E"
PALE="#BAE4D9"
FAIL="#D18879"
SOFT="#EFF3F6"
regular=Path("C:/Windows/Fonts/msyh.ttc")
bold=Path("C:/Windows/Fonts/msyhbd.ttc")
for path in (regular,bold):
    if path.exists():
        fm.fontManager.addfont(str(path))
family=fm.FontProperties(fname=str(regular)).get_name() if regular.exists() else "Noto Sans CJK SC"
plt.rcParams.update({"font.family":[family,"DejaVu Sans"],"font.size":11,
    "text.color":NAVY,"axes.labelcolor":SLATE,"xtick.color":SLATE,
    "ytick.color":SLATE,"axes.unicode_minus":False,"svg.fonttype":"path",
    "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
    "axes.edgecolor":GRID,"axes.linewidth":0.9,"savefig.facecolor":BG,"figure.facecolor":BG})


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def fmt(x):
    if x>=1e7:
        return f"{x/1e8:.3f}亿"
    return f"{round(x, 8):,.2f}".rstrip("0").rstrip(".")


def score(x):
    if x >= 1e7:
        return fmt(x)
    return f"{x+1e-9:,.2f}"


def header(fig, label, title, desc):
    fig.text(.054,.946,label,fontsize=11,color=GREEN,fontweight="bold",va="center")
    fig.text(.054,.873,title,fontweight="bold",fontsize=22,va="center")
    fig.text(.054,.807,desc,fontsize=11.5,color=SLATE,va="center")
    fig.add_artist(plt.Line2D([.054,.946],[.767,.767],lw=.85,color=GRID,transform=fig.transFigure))


def export(fig, folder, base):
    for ext in ("png","svg"):
        fig.savefig(folder / f"{base}.{ext}",dpi=210)
    plt.close(fig)


def setup_axis(ax,y):
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,linewidth=.75)
    ax.tick_params(length=0,pad=7)
    if min(y)>0 and max(y)/min(y)>100:
        ax.set_yscale("log")
        ax.set_ylim(min(y)*0.18,max(y)*6)
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
        return
    delta=max(max(y)-min(y), .1*abs(max(y)), 1)
    ax.set_ylim(max(0,min(y)-.27*delta),max(y)+.36*delta)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, pos:fmt(v)))


def convergence(folder, stats, rows, full=False):
    fig=plt.figure(figsize=(13.4,6.85))
    header(fig,"LACE    /    AIRCRAFT LANDING                                     01     进化轨迹",
        "开发集与测试集的 CPI 收敛曲线" if not full else "全程 CPI 与初始失败罚值",
        "每轮保留 10 个算法。CPI 为逐实例最低可行罚分的平均值，越低越好。第 0 轮为初始组合。")
    log_note=False
    for i,(key,label,c) in enumerate([("dev","开发集",BLUE),("test","测试集",GREEN)]):
        y=np.array([float(r[key+"_cpi"]) for r in rows])
        x=np.arange(len(y))
        if not full and key=="dev" and y[0]>1e8:
            x,y=x[1:],y[1:]
        note=f"第 {x[0]} 至 {x[-1]} 轮"
        change=(1-y[-1]/y[0])*100 if y[0] else 0
        improvement=("下降" if change>0 else "上升")+f" {abs(change):.2f}%" if abs(change)>.005 else "基本持平"
        if y[0]>1e8:
            improvement="含失败罚值"
        left=.093+i*.475
        fig.text(left,.70,f"{label}  ·  {int(stats['initial_'+key]['valid'])+int(stats['initial_'+key]['uncovered'])} 个实例",fontsize=14.5,fontweight="bold")
        fig.text(left,.645, f"{note}     {score(y[0])} → {score(y[-1])}    {improvement}",color=c,fontsize=11)
        ax=fig.add_axes([left,.226,.365,.375])
        setup_axis(ax,y)
        log_note=log_note or ax.get_yscale()=="log"
        ax.set_xticks(x)
        ax.set_xlim(min(x)-.34,max(x)+.34)
        ax.set_xlabel("进化轮次",labelpad=9)
        ax.plot(x,y,color=c,lw=2.3,marker="o",ms=6.5,mec=BG,mew=1.2)
        ax.scatter([x[-1]],[y[-1]],c=c,s=87,edgecolor=BG,zorder=3)
        idxs={0,len(x)-1}
        if not full and len(x)>4:
            idxs.add(2 if key=="dev" else 3)
        for j in sorted(idxs):
            if j>0 and j<len(y)-1 and min(j,len(y)-1-j)==1 and len(fmt(y[j]))>7:
                continue
            dx=(16 if key=="dev" else -12) if j not in (0,len(y)-1) else 0
            ax.annotate(score(y[j]),(x[j],y[j]),xytext=(dx,12), textcoords="offset points",
                        ha="center",va="bottom",fontsize=10,color=c,fontweight="bold",
                        bbox=dict(facecolor=BG,alpha=.95,edgecolor="none",pad=1))
    note=(f"开发集第 0 轮有 {stats['initial_dev']['uncovered']} 个实例未解，CPI 为 {float(rows[0]['dev_cpi'])/1e8:.2f} 亿。"
          "左图从首次全覆盖的第 1 轮开始。右图为搜索结束后复测。")
    if full:
        note="开发集使用对数纵轴，测试集使用线性纵轴。每个未解实例计入 100 亿罚值。测试分数未用于选择。"
    fig.text(.054,.061,note,fontsize=10,color=SLATE)
    export(fig,folder,"cpi_full" if full else "cpi_convergence")


def heatmap(folder,stats,rows):
    fig=plt.figure(figsize=(13.4,8.55))
    header(fig,"LACE    /    AIRCRAFT LANDING                                     02     互补性",
           "哪些算法为测试实例提供了最佳方案？",
           "每行代表一个测试实例，按数据文件和跑道数排列。深绿色表示移除该算法会使组合在此实例上的表现变差。")
    scores=[r for r in rows if r["group"]=="test" and int(r["iteration"])==stats["config"]["iterations"]]
    scores=sorted(scores,key=lambda r:(int(r["planes"]),int(r["runways"])))
    n=stats["config"]["portfolio"]
    h=[f"H{j+1:02d}" for j in range(n)]
    mat=np.array([[float(r[k]) for k in h] for r in scores])
    valid=mat<1e10
    best=np.isclose(mat,mat.min(axis=1)[:,None],rtol=1e-10,atol=1e-6)&valid
    unique=best&(best.sum(axis=1)[:,None]==1)
    marks=np.where(~valid,3,np.where(unique,2,np.where(best,1,0)))
    pal=[SOFT,PALE,GREEN,FAIL]
    for k,(text,code) in enumerate([("唯一最优",2),("并列最优",1),("可行但未最优",0),("未返回有效解",3)]):
        x=.055+k*.174
        fig.add_artist(patches.Rectangle((x,.713),.016,.019,transform=fig.transFigure,facecolor=pal[code]))
        fig.text(x+.023,.723,text,ha="left",va="center",fontsize=10.5)
    ax=fig.add_axes([.231,.143,.595,.495])
    ax.imshow(marks,aspect="auto",cmap=ListedColormap(pal),vmin=-.5,vmax=3.5,interpolation="nearest")
    ax.set_xticks(range(n),h,fontweight="bold")
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=8)
    ax.set_yticks([])
    for i,entry in enumerate(scores):
        f=entry["file"].replace("airland","AL").replace(".txt","")
        ax.text(-3.37,i,f+" · "+entry["index"],va="center",ha="left",fontsize=10.5)
        ax.text(-.77,i,entry["planes"]+" / "+entry["runways"],va="center",ha="right",fontsize=10.5)
        ax.text(n+1.35,i,fmt(mat[i].min()),va="center",ha="right",fontsize=10.5)
        for j in range(n):
            if unique[i,j]:
                ax.text(j,i,"★",color=BG,fontsize=11,va="center",ha="center",fontfamily="DejaVu Sans")
    ax.text(-3.37,-1.15,"文件 · 索引",color=SLATE,va="center",fontsize=10)
    ax.text(-.77,-1.15,"飞机 / 跑道",ha="right",color=SLATE,va="center",fontsize=10)
    ax.text(n+1.35,-1.15,"最低罚分",ha="right",color=SLATE,va="center",fontsize=10)
    for j in range(n):
        ax.axvline(j+.5,color=BG,lw=2)
        ax.text(j,len(scores)+.14,str(int(unique[:,j].sum())),color=GREEN,ha="center",va="center",fontsize=11,fontweight="bold")
    for i in range(len(scores)-1):
        ax.axhline(i+.5,color=BG,lw=3 if scores[i]["file"]!=scores[i+1]["file"] else 1.45)
    ax.text(-.77,len(scores)+.14,"唯一最优次数",color=GREEN,va="center",ha="right",fontweight="bold",fontsize=10.5)
    ax.spines["bottom"].set_visible(False)
    fig.text(.055,.042,"AL5 · 1 代表 airland5.txt 的索引 1。星号标出唯一最优。算法编号按最终组合中的位置排列。",color=SLATE,fontsize=10)
    export(fig,folder,"complementarity")


def sizes(folder, curve):
    fig=plt.figure(figsize=(11.6,6.65))
    header(fig,"LACE    /    AIRCRAFT LANDING                                     03     组合规模",
        "不同规模的算法组合在测试集上的表现",
        "实线按开发集 CPI 选择子集。虚线在测试集上事后挑选，只用于表示样本内可达到的最低 CPI。")
    x=np.array([int(r["k"]) for r in curve])
    dev_pick=np.asarray([float(r["test_of_dev_choice"]) for r in curve])
    hindsight=np.asarray([float(r["test_oracle_cpi"]) for r in curve])
    ax=fig.add_axes([.114,.207,.814,.431])
    offscale=dev_pick[0]>1e8
    setup_axis(ax,np.r_[dev_pick[1:] if offscale else dev_pick,hindsight])
    ax.set_xlim(.7,x[-1]+.30)
    ax.set_ylabel("测试集 CPI     越低越好",labelpad=14)
    ax.set_xticks(x)
    ax.set_xlabel("子集中的算法数量", labelpad=9)
    plotted=dev_pick.copy()
    if offscale:
        plotted[0]=np.nan
    ax.plot(x,plotted,color=BLUE,marker="o",lw=2.35,ms=7,label="按开发集选择")
    ax.plot(x,hindsight,color=GOLD,ls=(0,(4,3)),marker="s",ms=5,mfc=BG,mec=GOLD,mew=1.5,lw=1.9,label="测试集事后最优")
    ax.legend(loc="lower left",bbox_to_anchor=(0,1.01),ncol=2,frameon=False,borderaxespad=0)
    for j in (int(offscale),len(curve)-1):
        ax.annotate(fmt(dev_pick[j]),(x[j],dev_pick[j]),(20 if j==1 else 0,12),textcoords="offset points",
                    color=BLUE,ha="center",fontweight="bold",fontsize=11)
    k=next(int(row["k"]) for row in curve if np.isclose(float(row["test_oracle_cpi"]),hindsight[-1],rtol=1e-10,atol=1e-6))
    fig.text(.068,.052,f"枚举 {2**len(x)-1:,} 个非空子集。按开发集选择的单算法 H09 未解 1 例，含罚值的 CPI 为 6.67 亿，实线从 2 个算法起绘。",fontsize=10,color=SLATE)
    export(fig,folder,"subset_size")


def coverage(folder, rows):
    fig=plt.figure(figsize=(12.4,6.9))
    header(fig,"LACE    /    AIRCRAFT LANDING                                     04     开发集诊断",
           "区分求解覆盖率与可行方案质量",
           "左图统计每轮至少有一个算法返回有效解的实例数。右图只比较所有轮次均有可行解的相同实例。")
    x=np.arange(len(rows))
    count=np.array([int(r["portfolio_valid"]) for r in rows])
    fixed=int(rows[0]["common_cases"])
    raw=np.array([float(r["common_cpi"]) for r in rows])
    archive=np.array([float(r["common_archive"]) for r in rows])
    left=fig.add_axes([.085,.228,.344,.407])
    right=fig.add_axes([.553,.228,.38,.407])
    fig.text(.085,.70,"开发集有效解覆盖数",fontsize=14,fontweight="bold")
    fig.text(.553,.70,f"共同覆盖的 {fixed} 个实例的平均罚分",fontsize=14,fontweight="bold")
    left.bar(x,[34]*len(rows),color=SOFT,width=.66)
    left.bar(x,count,color=GREEN,width=.66)
    strict=np.array([int(r["strict_valid"]) for r in rows])
    left.scatter(x,strict,color=GOLD,edgecolor="white",s=42,zorder=4)
    left.set_ylim(0,39.6)
    left.set_yticks([0,10,20,30,34])
    left.set_axisbelow(True)
    left.grid(axis="y", color=GRID,linewidth=.8)
    left.set_xlim(-.65,len(x)-.35)
    left.tick_params(length=0,pad=6)
    for j,v in enumerate(count):
        left.text(j,v+1.5,str(v),color=GREEN,ha="center",fontsize=10.5,fontweight="bold")
    setup_axis(right,np.r_[raw,archive])
    right.plot(x,raw,color=BLUE,lw=2.4,marker="o",ms=6.5)
    right.plot(x,archive,color=GOLD,lw=1.7,ls="--",marker="s",mfc=BG,ms=4.5)
    right.set_xlim(-.4,len(rows)-.6)
    for j in (0,len(x)-1):
        right.annotate(fmt(raw[j]),(j,raw[j]),(0,11),textcoords="offset points",
                       color=BLUE,fontsize=10.5,ha="center",fontweight="bold")
    for ax in (left,right):
        ax.set_xticks(x)
        ax.set_xlabel("进化轮次",labelpad=9)
    fig.text(.055,.068,"橙点表示严格限制为 10 秒时的覆盖数。",fontsize=10,color=SLATE)
    fig.text(.51,.068,"蓝线为当轮组合，橙色虚线为历轮所有已评候选的逐实例最低罚分均值。",fontsize=9.7,color=SLATE)
    export(fig,folder,"coverage_quality")


def render(root):
    folder=root/"analysis"
    summary=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    progression=read(folder/"convergence.csv")
    cases=read(folder/"scores.csv")
    assert len(progression)==summary["config"]["iterations"]+1
    convergence(folder,summary,progression)
    convergence(folder,summary,progression,True)
    heatmap(folder,summary,cases)
    sizes(folder,read(folder/"size_curve.csv"))
    if (folder/"coverage.csv").is_file():
        rows=read(folder/"coverage.csv")
        if int(rows[0]["common_cases"])>0:
            coverage(folder,rows)


if __name__=="__main__":
    render(Path(sys.argv[1]))
