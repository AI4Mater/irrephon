"""Exercise the complete graphene benchmark with independent radial forces."""
import tempfile
from pathlib import Path
from shutil import copyfile

import numpy as np

from irrephon.io.vasp import outcar_header
from irrephon.symmetry.structure import Crystal
from .benchmark_3x3 import BASE, STRAINS, fit, direct, primitive_design
from irrephon.harmonic.dynamical import dynamical_matrix


def simulate(path, length):
    host = Crystal.from_poscar(path / "POSCAR", masses={"C":12.})
    force = np.zeros_like(host.cartesian)
    # Include multiple periodic neighbors of a given site in the small K cell.
    for a, x in enumerate(host.cartesian):
        bonds = []
        for i in (-1,0,1):
            for j in (-1,0,1):
                vectors = host.cartesian - x + host.lattice @ [i,j,0]
                vectors[:, 2] -= 20*np.rint(vectors[:, 2]/20)
                for v in vectors:
                    r = np.linalg.norm(v)
                    if .5 < r < 1.8:
                        bonds.append(v)
                        dr = r-length
                        force[a] += (2+15*dr-23*dr**2)*v/r
        assert len(bonds) == 3
    with (path / "OUTCAR").open("w") as f:
        f.write("EDIFF is reached\nfree energy TOTEN = -181.67427 eV\n")
        f.write(outcar_header(host.lattice) + "TOTAL-FORCE\n")
        np.savetxt(f, np.column_stack((host.cartesian, force)), fmt="%.12f")
        f.write("Elapsed time (sec)\n")


def exact_spectrum(c, length, q, scale):
    # Independent analytic Hessian at a uniform dilation.
    phi = np.zeros((6,6), complex)
    r = length*scale
    dr = r-length
    transverse = (2+15*dr-23*dr**2)/r
    for cell in np.array([[0,0,0],[0,-1,0],[-1,-1,0]]):
        axis = c.lattice @ (cell+c.frac[1]-c.frac[0])/length
        h = transverse*np.eye(3)+(15-46*dr-transverse)*np.outer(axis,axis)
        phase = np.exp(2j*np.pi*(cell@q))
        leg = np.hstack([-np.eye(3), phase*np.eye(3)])
        phi += leg.conj().T @ h @ leg
    return np.linalg.eigvalsh(phi)/c.masses[0]


def check(root):
    c = primitive_design().cell.model.crystal
    length = np.linalg.norm(c.lattice[:,0])/np.sqrt(3)
    copyfile(BASE/"manifest.json", root/"manifest.json")
    for pos in BASE.rglob("POSCAR"):
        folder = root/pos.parent.relative_to(BASE)
        folder.mkdir(parents=True)
        copyfile(pos, folder/"POSCAR")
        simulate(folder, length)
    prediction = fit(root)
    states = [direct(root, k, v) for k,v in STRAINS.items()]
    ds = 2*np.log(STRAINS["tension"]/STRAINS["compression"])
    for q, start in [(np.zeros(3),3), (np.array([1/3,1/3,0]),0)]:
        low, high = [np.linalg.eigvalsh(dynamical_matrix(s,p,q))[start:] for s,p in states]
        measured = -.5*np.log(high/low)/ds
        gamma = prediction.modes(q).gamma[start:]
        print("Synthetic gamma", gamma, "max difference", abs(measured-gamma).max())
        def reference(step):
            lo, hi = [exact_spectrum(c,length,q,s)[start:] for s in (1-step,1+step)]
            return -.25*np.log(hi/lo)/np.log((1+step)/(1-step))
        print("errors vs analytic slopes, infinitesimal and finite strain",
              abs(gamma-reference(1e-5)).max(), abs(measured-reference(.005)).max())
        np.testing.assert_allclose(gamma, reference(1e-5), atol=1e-4)
        np.testing.assert_allclose(measured, reference(.005), atol=.002)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
