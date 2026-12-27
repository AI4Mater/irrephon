"""Plot dispersion, area response and the digitized PRB Fig. 6(a)."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from . import benchmark_3x3 as bench
from .digitize_fig6a import BRANCHES, KNOTS, OUT, SETS, path_coords
from .gruneisen import response
from irrephon.anharmonic.gruneisen import mode_derivatives
from irrephon.harmonic.dynamical import dynamical_matrix
from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.design import OrderPlan

INK, GREY, BLUE, RED, JADE, GOLD = "#132e43","#536878","#2b64ba","#be4924","#00776d","#936314"
COLORS = [BLUE,"#799348",RED,"#9460a6"]
END = KNOTS[-1]
LABELS = ["Γ","M","K","Γ"]
MODES = [(0,"B₂g",[1]), (0,"E₂g",[4,5]), (2,"E″",[0,1]), (2,"A₂′",[2]),
         (2,"E′",[3,4]), (2,"A₁′",[5])]
plt.rcParams.update({"font.size":10, "text.color":INK,"axes.labelcolor":INK,
                     "xtick.color":INK,"ytick.color":GREY,"axes.edgecolor":"#a5b6bf",
                     "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})


def load(name):
    return np.genfromtxt(OUT/name, delimiter=",", names=True, dtype=None, encoding="utf8")


def spectra(result, s):
    rows = []
    for a,b in path_coords(s):
        q = np.array([a,b,0])
        D = dynamical_matrix(result.cubic.crystal, result.pairs, q)
        H = result.derivative(q)
        # Resolve reflection parity before diagonalizing, including at crossings.
        for matrix in (D,H):
            if np.max(abs(matrix[np.ix_([2,5],[0,1,3,4])])) > 1e-7:
                raise ValueError("graphene mirror sectors mix")
        row = []
        for group in ([2,5],[0,1,3,4]):
            ix = np.ix_(group,group)
            m = mode_derivatives(D[ix],H[ix])
            row.extend(zip(m.frequencies,m.gamma))
        rows.append(row)
    return np.array(rows)


def direct_points():
    """Only compare complete signed pairs at both strains. Z is independently resolvable."""
    values = np.full((4,6),np.nan)
    def complete(axis):
        return all((bench.BASE/label/(axis+sign)/"OUTCAR").exists()
                   for label in bench.STRAINS for sign in "pm")
    if not complete("z"):
        return values
    full = complete("x")
    states = []
    for label, factor in bench.STRAINS.items():
        if full:
            c,pairs = bench.direct(bench.BASE,label,factor)
            states.append([dynamical_matrix(c,pairs,[*path_coords(t),0]) for t in KNOTS[[0,2]]])
        else:
            c = bench.strained(bench.primitive_design().cell.model.crystal,factor)
            host = bench.supercell_crystal(c,bench.SUPERCELL)
            u = np.zeros((3,2,3))
            u[0,0,2] = 1
            seen = set()
            plus,minus = [bench.forces(bench.BASE/label,"z"+sign,host,h*u,seen)
                          for sign,h in zip("pm",(bench.STEP,-bench.STEP))]
            patterns = [(bench.SUPERCELL,v) for v in (u,np.roll(u,1,axis=2))]
            plan = OrderPlan.from_patterns(OrderMesh(c,bench.SUPERCELL,2),patterns)
            y = (plus-minus).ravel()/(2*bench.STEP)
            A = plan.matrix[:len(y)]
            x,_,rank,_ = np.linalg.lstsq(A,y,rcond=1e-9)
            assert rank == 2
            bench.report_fit(label+" z",y,A@x,1)
            pairs = plan.model.pairs(x)
            states.append([dynamical_matrix(c,pairs,q) for q in (np.zeros(3),np.array([1/3,1/3,0]))])
    for i,node in enumerate([0,2]):
        for group,offset in [([2,5],0),([0,1,3,4],2)]:
            if offset and not full:
                continue
            start = 0 if node else len(group)//2
            lo,hi = [np.linalg.eigvalsh(state[i][np.ix_(group,group)])[start:] for state in states]
            if np.min([lo,hi]) <= 0:
                raise ValueError("unstable mode at comparison point")
            values[node,offset+start:offset+len(group)] = -.25*np.log(hi/lo)/np.log(1.005/.995)
    values[-1] = values[0]
    return values


def frame(title, subtitle, page):
    fig = plt.figure(figsize=(10,10.7))
    fig.text(.082,.96,"GRAPHENE    /    LATTICE DYNAMICS",weight="bold",size=10,color=JADE)
    fig.text(.95,.96,f"{page:02d}   /   03",ha="right",color=GREY)
    fig.text(.08,.912,title,weight="bold",size=21)
    fig.text(.082,.878,subtitle,size=10.8,color=GREY)
    fig.text(.082,.029,"Fu et al.   •   Phys. Rev. B 100, 014303 (2019)   •   Fig. 6(a), p. 17",size=9,color=GREY)
    return fig


def axes(ax, limits=None):
    ax.set_xlim(0,END)
    ax.set_xticks(KNOTS,LABELS)
    ax.grid(axis="y",color="#e2e9ec",lw=.75)
    ax.set_axisbelow(True)
    for t in KNOTS[1:-1]:
        ax.axvline(t,color="#b2c3cd",ls="--",lw=.8)
    if limits:
        ax.set_ylim(*limits)
    ax.tick_params(length=3)


def line(color,label,style="-",marker=None):
    return Line2D([],[],color=color,label=label,ls=style,marker=marker,lw=1.7,ms=6)


def key(fig,items,y=.837):
    fig.legend(handles=items,loc="center left",bbox_to_anchor=(.075,y),
               frameon=False,ncol=len(items),fontsize=9.5,columnspacing=1.45)


def save(fig,pdf,stem):
    pdf.savefig(fig)
    fig.savefig(OUT/(stem+".png"),dpi=160)
    plt.close(fig)


def visible_gamma(s,v,j):
    g = v[:,j,1].copy()
    if j==0:
        g[(s<.15)|(s>END-.15)] = np.nan
    # Break lines where adjacent frequency ranks exchange strain slopes.
    if j in (3,4):
        a,b = v[:,3,1],v[:,4,1]
        same = abs(np.diff(a))+abs(np.diff(b))
        swapped = abs(a[1:]-b[:-1])+abs(b[1:]-a[:-1])
        g[1:][(same>.15)&(swapped<.2*same)] = np.nan
    return g


def overview(pdf,s,data,direct,summary):
    latest = list(data)[-1]
    v = data[latest]
    fig = frame("Dispersion and area Grüneisen parameters",
                f"Graphene   /   {latest} harmonic and cubic mesh   /   Frequencies in THz, γ = −d ln ω / d ln A",1)
    ax,ag = [fig.add_axes([.1,y,.84,.235]) for y in (.57,.28)]
    for j in range(6):
        color = JADE if j<2 else INK
        ax.plot(s,v[:,j,0],color=color,lw=1.65)
        gamma = visible_gamma(s,v,j)
        ag.plot(s,gamma,color=color,lw=1.65)
        ag.scatter(KNOTS,direct[:,j],s=35,c=RED,zorder=5,edgecolor="white",lw=.7,clip_on=False)
    key(fig,[line(JADE,"Out of plane"),line(INK,"In plane"),line(RED,"Direct DFT at ±0.5% linear strain","","o")])
    axes(ax)
    axes(ag,(-2.6,3.3))
    ax.set_ylabel("Frequency  (THz)")
    ag.set_ylabel("Area γ")
    ag.axhline(0,color=GREY,lw=.75)
    fig.text(.1,.227,"Optical modes at Γ and K",weight="bold",size=12)
    table = fig.add_axes([.095,.107,.85,.102])
    table.axis("off")
    def number(a):
        return "—" if not np.isfinite(a) else f"{a:+.3f}"
    contents = [[k]+[number(a) for a in vals] for k,vals in summary.items()]
    obj = table.table(cellText=contents,colLabels=["Area γ","Γ  B₂g","Γ  E₂g","K  E″","K  A₂′","K  E′","K  A₁′"],
                      colWidths=[.25]+[.125]*6,cellLoc="center",bbox=[0,0,1,1])
    for (i,j),cell in obj.get_celld().items():
        cell.set_facecolor(INK if i==0 else "#edf4f5" if i%2 else "white")
        cell.set_edgecolor("white")
        cell.set_text_props(color="white" if i==0 else INK,fontsize=9.4)
    fig.text(.1,.079,"Doublets use the mean of both values. Dashes indicate pending measurements. P2 and P3 exchange rank near K.",size=9,color=GREY)
    fig.text(.1,.059,"The ZA slope near Γ is mesh sensitive. Its γ is omitted near Γ here and the vertical range is limited.",size=9,color=GREY)
    save(fig,pdf,"dispersion")


def panels(pdf,s,data,direct,curves,markers):
    fig = frame("Where the meshes disagree",
                "Curves are grouped by mirror symmetry, then ordered by frequency within each sector.",2)
    handles = [line(BLUE,"Fu strain FT"),line(BLUE,"Fu points","","o"),line(RED,"Fu 3×3","--"),
               line(INK,"Our Sₖ"),line(GOLD,"Our strain","","D")]
    if len(data)>1:
        handles.append(line(JADE,"Our 3×3"))
    key(fig,handles)
    for j,b in enumerate(BRANCHES):
        ax = fig.add_axes([.1+.46*(j%2),.625-.249*(j//2),.373,.158])
        for k in [0,2]:
            ax.plot(s,curves[k,j],color=[BLUE,RED][k//2],ls=["-","--"][k//2],lw=1.4)
        for k,v in enumerate(data.values()):
            g = visible_gamma(s,v,j)
            ax.plot(s,g,color=[INK,JADE][k],lw=1.6)
        rows = markers[(markers["branch"]==b)&(markers["use"]=="marker")]
        ax.scatter(rows["s"],rows["gamma"],c=BLUE,s=23,clip_on=False,zorder=5)
        ax.scatter(KNOTS,direct[:,j],marker="D",s=30,c=GOLD,clip_on=False,zorder=6)
        axes(ax,[(-24,0),(-1.8,0),(-.6,1),(0,2.9),(.5,2.6),(1.3,3.1)][j])
        ax.set_title(b+("   /   out of plane" if j<2 else "   /   in plane"),loc="left",fontsize=11,weight="bold")
        ax.set_ylabel("Area γ")
    fig.text(.1,.071,"Each panel uses its own scale. Z1 excludes our near-Γ extrapolation. Fu’s axis break is left as a gap.",size=9,color=GREY)
    fig.text(.1,.052,"The six-atom Sₖ cell samples Γ, K and K̄. Its off-mesh curves illustrate interpolation on a coarse mesh.",size=9,color=GREY)
    save(fig,pdf,"branches")


def reconstruction(pdf,s,curves,markers):
    fig = frame("Fu’s Fig. 6(a)   /   vector reconstruction",
                "Blue symbols are finite-strain data. The blue line is their Fourier interpolation. BID curves use cubic derivatives.",3)
    key(fig,[line(c,n) for c,n in zip(COLORS,["Strain FT","2×2 BID","3×3 BID","2Sₖ BID"])])
    for y,h,lim in [(.318,.476,(-1.6,3.05)),(.135,.16,(-25,-1.6))]:
        ax=fig.add_axes([.1,y,.84,h])
        for k,c in enumerate(COLORS):
            for row in curves[k]:
                ax.plot(s,row,lw=1.12,color=c)
        for sector,marker in [("Z","D"),("P","o")]:
            rows=markers[np.char.startswith(markers["branch"],sector)]
            ax.scatter(rows["s"],rows["gamma"],color=BLUE,marker=marker,s=25,zorder=5)
        axes(ax,lim)
        ax.set_ylabel("Area γ")
        if y>.3:
            ax.xaxis.tick_top()
        else:
            ax.set_yticks([-5,-10,-15,-20,-25])
    fig.text(.1,.077,"Diamonds show out-of-plane modes and circles show in-plane modes. The two vertical scales were calibrated separately.",size=9,color=GREY)
    fig.text(.1,.057,"The lines omit the first drawing interval at each Γ endpoint. The symbols retain the original plotted positions.",size=9,color=GREY)
    save(fig,pdf,"fu_reconstructed")


def main():
    ref = load("fu_curves.csv")
    markers = load("fu_markers.csv")
    s = np.unique(ref["s"])
    for t in KNOTS:
        s[np.argmin(abs(s-t))] = t
    curves = np.empty((4,6,len(s)))
    for j,b in enumerate(BRANCHES):
        for k,name in enumerate(SETS):
            rows = ref[(ref["branch"]==b)&(ref["source"]==name)]
            np.testing.assert_allclose(rows["s"],s,atol=1e-8)
            curves[k,j] = rows["gamma"]
        points = markers[(markers["branch"]==b)&(markers["s"]>0)&(markers["s"]<END-1e-5)]
        np.testing.assert_allclose(np.interp(points["s"],s,curves[0,j]), points["gamma"],
                                   atol=.025 if j==0 else .005)
    assert len(s)==901
    data = {"Sₖ": spectra(response(),s)}
    if all((p.parent/"OUTCAR").exists() for p in bench.BASE.glob("h*/POSCAR")) and (
            bench.BASE/"equilibrium"/"OUTCAR").exists():
        data["3×3"] = spectra(bench.fit(bench.BASE),s)
    direct = direct_points()
    with (OUT/"predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["mesh","branch","s","q1","q2","THz","gamma"])
        for mesh,v in data.items():
            for j,b in enumerate(BRANCHES):
                for t,(a,r),(freq,g) in zip(s,path_coords(s),v[:,j]):
                    writer.writerow([mesh,b,f"{t:.9f}",f"{a:.9f}",f"{r:.9f}",f"{freq:.7f}",f"{g:.7f}"])
    def reduce_modes(vals):
        return np.array([np.mean(vals[i,j]) for i,_,j in MODES])
    measured = np.full((4,6),np.nan)
    for row in markers:
        if row["use"]=="marker":
            i = np.argmin(abs(KNOTS-row["s"]))
            if abs(KNOTS[i]-row["s"])<1e-6:
                measured[i,BRANCHES.index(row["branch"])] = row["gamma"]
    indices = np.searchsorted(s,KNOTS)
    summary = {"Fu strain markers":reduce_modes(measured)}
    for key,v in data.items():
        summary["Our "+key] = reduce_modes(v[indices,:,1])
    summary["Our direct DFT"] = reduce_modes(direct)
    for name,vals in summary.items():
        print(name,vals.round(4))
    with (OUT/"comparison.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["point","mode","source","gamma","delta_vs_Fu_marker","delta_vs_our_direct"])
        for k,(node,label,_) in enumerate(MODES):
            for name,vals in summary.items():
                w.writerow([LABELS[node],label,name,vals[k],vals[k]-summary["Fu strain markers"][k],
                            vals[k]-summary["Our direct DFT"][k]])
            if node==2:
                for name,g in zip(SETS,curves):
                    value=reduce_modes(g[:,indices].T)[k]
                    w.writerow(["K",label,"Fu curve "+name,value,value-summary["Fu strain markers"][k],
                                value-summary["Our direct DFT"][k]])
    with (OUT/"path_comparison.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["branch","s","q1","q2","Fu_marker","Fu_strain_FT","Fu_2I","Fu_3I","Fu_2SK",
                    *data.keys(), "our_direct"])
        for j,b in enumerate(BRANCHES):
            for i,(t,(a,r)) in enumerate(zip(s,path_coords(s))):
                points = markers[(markers["branch"]==b)&(abs(markers["s"]-t)<1e-7)&
                                 (markers["use"]=="marker")]
                ref_value = points["gamma"][0] if len(points) else np.nan
                values = [v[i,j,1] for v in data.values()]
                measured_value = direct[i//300,j] if i%300==0 else np.nan
                w.writerow([b,*[f"{v:.8f}" if np.isfinite(v) else "" for v in
                                [t,a,r,ref_value,*curves[:,j,i],*values,measured_value]]])
    with PdfPages(OUT/"graphene.pdf") as pdf:
        overview(pdf,s,data,direct,summary)
        panels(pdf,s,data,direct,curves,markers)
        reconstruction(pdf,s,curves,markers)


if __name__ == "__main__":
    main()
