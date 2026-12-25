"""Digitize the vector artwork in the local APS PDF, page 17, panel 6(a)."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fig6a"
PAPER = ROOT.parents[1] / "PhysRevB.100.014303.pdf"
# Names identify out-of-plane and in-plane branches by frequency within each sector.
BRANCHES = ("Z1", "Z2", "P1", "P2", "P3", "P4")
SETS = ("strain_FT", "2I", "3I", "2SK")
KNOTS = np.array([0., 1., 1+1/np.sqrt(3), 1+np.sqrt(3)])
NODES = np.array([[0.,0.],[.5,0.],[1/3,1/3],[0.,0.]])
# The panel is drawn twice, clipped to separate vertical ranges.
PATHS = [[38,39,41,44], *[list(range(i,i+4)) for i in range(46,66,4)]]
LOWER = [[235,237,240,243], [245,246,247,248]]
BLUE = (0.,0.,1.)


def path_coords(s):
    return np.stack([np.interp(s, KNOTS, v) for v in NODES.T], axis=-1)


def sample(path, x):
    """Evaluate straight lines and cubic Béziers using x as independent variable."""
    result = np.full(len(x), np.nan)
    for item in path["items"]:
        assert item[0] in ("l","c")
        p = np.array([tuple(v) for v in item[1:]])
        assert p[-1,0] >= p[0,0]
        ix = (x >= p[0,0]-.0001) & (x <= p[-1,0]+.0001)
        if not ix.any():
            continue
        if len(p) == 2:
            result[ix] = np.interp(x[ix], *p.T)
        else:
            def evaluate(t, coord):
                a,b,c,d = p[:,coord]
                return (1-t)**3*a + 3*t*(1-t)**2*b + 3*t*t*(1-t)*c + t**3*d
            assert np.all(np.diff(evaluate(np.linspace(0,1,101),0)) >= 0)
            lo, hi = np.zeros(ix.sum()), np.ones(ix.sum())
            for _ in range(36):
                t = (lo+hi)/2
                left = evaluate(t,0) < x[ix]
                lo, hi = np.where(left,t,lo), np.where(left,hi,t)
            result[ix] = evaluate((lo+hi)/2,1)
    return result


def extract():
    import pymupdf
    OUT.mkdir(exist_ok=True)
    with pymupdf.open(PAPER) as doc:
        drawings = doc[16].get_drawings()
    d = drawings
    top, low = [d[i]["rect"] for i in (36,233)]
    X = np.array([top.x0, d[66]["rect"].x0, d[66]["rect"].x1, top.x1])
    np.testing.assert_allclose((X-X[0])/(X[1]-X[0]), KNOTS, atol=3e-5)
    ticks = [d[i]["rect"].y0 for i in range(16,26)]
    upper = np.poly1d(np.polyfit(ticks, np.arange(-1.5,3.1,.5), 1))
    lower = np.poly1d(np.polyfit([d[i]["rect"].y0 for i in (229,230)], [-20,-10], 1))
    np.testing.assert_allclose(upper(ticks), np.arange(-1.5,3.1,.5), atol=.0002)
    dx = low.x0-top.x0
    # Use one third of the original 100 steps per Γ–M interval as a sampling step.
    s = np.concatenate([np.linspace(a,b,301)[:-1] for a,b in zip(KNOTS,KNOTS[1:])] + [KNOTS[-1:]])
    x = np.interp(s,KNOTS,X)
    colors = [d[i]["color"] for i in range(257,261)]
    with (OUT/"fu_curves.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["source","branch","s","q1","q2","gamma","axis"])
        for j, paths in enumerate(PATHS):
            for k, i in enumerate(paths):
                assert d[i]["color"] == colors[k]
                y = sample(d[i],x)
                g = np.where((y>=top.y0)&(y<=top.y1), upper(y), np.nan)
                axis = np.where(np.isfinite(g),"upper","gap").astype("U8")
                if j < 2:
                    path = d[LOWER[j][k]]
                    assert path["color"] == colors[k]
                    z = sample(path,x+dx)
                    keep = (z>=low.y0)&(z<=low.y1)&~np.isfinite(g)
                    g[keep], axis[keep] = lower(z[keep]), "lower"
                # Near Γ the artwork joins singular/zero acoustic values to optical
                # ones. Retain only the interior beyond the first drawing interval.
                mask = (x < X[0]+.73)|(x > X[-1]-.84)
                g[mask], axis[mask] = np.nan, "endpoint"
                assert np.isfinite(g).sum() > 400
                for t,(a,b),v,tag in zip(s,path_coords(s),g,axis):
                    writer.writerow([SETS[k],BRANCHES[j],f"{t:.9f}",f"{a:.9f}",f"{b:.9f}",
                                     f"{v:.6f}",tag])
    # The artwork repeats some symbols at path junctions. Keep one per branch.
    groups = [(67,75),(75,93),(93,121),(121,157),(157,193),(193,229),(250,256)]
    rows = {}
    for j,(start,end) in enumerate(groups):
        for i in range(start,end):
            if d[i]["fill"] != BLUE:
                continue
            r = d[i]["rect"]
            a,b = (r.x0+r.x1)/2, (r.y0+r.y1)/2
            t = np.interp(a-(dx if j==6 else 0),X,KNOTS)
            snaps = np.r_[KNOTS,1/3,2/3,(KNOTS[2]+KNOTS[3])/2]
            site = snaps[np.argmin(abs(snaps-t))]
            assert abs(site-t) < .00005
            g = (lower if j==6 else upper)(b)
            key = (site,BRANCHES[j%6])
            if key in rows:
                assert abs(rows[key]-g)<.001
            rows[key] = g
    assert len(rows)==38, len(rows)
    with (OUT/"fu_markers.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["branch","s","q1","q2","gamma","use"])
        for (t,branch),g in sorted(rows.items()):
            a,b = path_coords(t)
            tag = "unassigned" if t in (0,KNOTS[-1]) and branch=="P2" else "marker"
            writer.writerow([branch,f"{t:.9f}",f"{a:.9f}",f"{b:.9f}",f"{g:.6f}",tag])


if __name__ == "__main__":
    extract()
