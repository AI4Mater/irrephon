"""Rigid translation of graphene's p001 pairs and propagation to the two fit windows."""

import json
import os
import re
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from irrephon.realspace import read_force_table

from .quartic_diagnosis import load
from .quartic_gamma import BASE
from .quartic_k200 import force, sensitivity

ROOT = BASE.parent / "gamma_quartic_translation"
REMOTE = "~/fu_graphene_cubic/gamma_quartic_translation"
GRID = np.array([20, 20, 168])
SHIFT = np.array([0.37, 0.23, 0.41]) / GRID


def shifted(path):
    lines = path.read_text().splitlines()
    if lines[7].strip() != "Direct" or len(lines) != 10:
        raise ValueError(f"{path}: expected two fractional sites")
    coords = np.array([s.split() for s in lines[8:]], float)
    new = (coords + SHIFT) % 1
    np.testing.assert_allclose((new - coords - SHIFT + 0.5) % 1 - 0.5, 0, atol=1e-14)
    return "\n".join(lines[:8] + [" ".join(f"{x:.17g}" for x in row) for row in new]) + "\n"


def records():
    data = json.loads((BASE / "manifest.json").read_text())
    axis = np.array(data["measurements"][0]["directions"])[1, 0, 0, 0]
    pairs = {}
    for rec in data["records"]:
        u = np.asarray(rec["shift"])[0, 0]
        t = round(u @ axis, 6)
        if abs(t) in (0.008, 0.024):
            np.testing.assert_allclose(u, t * axis, atol=1e-12)
            pairs[t] = rec["id"]
    if set(pairs) != {-0.024, -0.008, 0.008, 0.024}:
        raise ValueError("expected two signed pairs")
    return pairs


def grids(path):
    lines = [s for s in path.read_text().splitlines() if "dimension x,y,z" in s or "support grid " in s]
    return np.array([re.findall(r"NG[XYZ]F?\s*=\s*(\d+)", row) for row in lines], int)


def prepare():
    ROOT.mkdir(exist_ok=False)
    for t, name in records().items():
        old, new = BASE / name, ROOT / name
        np.testing.assert_array_equal(grids(old / "OUTCAR"), [GRID, 2 * GRID, 4 * GRID])
        new.mkdir()
        (new / "POSCAR").write_text(shifted(old / "POSCAR"))
        for f in ["INCAR", "KPOINTS"]:
            (new / f).write_bytes((old / f).read_bytes())
        print(t, name)


def collect():
    names = list(records().values())
    if all((ROOT / name / "forces.txt").exists() for name in names):
        return
    cmd = f"cd {REMOTE} && set -e\n"
    for name in names:
        cmd += f"""grep -q 'Elapsed time (sec)' {name}/OUTCAR
grep -A2 'name="forces"' {name}/vasprun.xml > {name}/forces.txt
cmp {name}/POTCAR ../gamma_quartic/{name}/POTCAR
"""
    files = ("POSCAR", "KPOINTS", "INCAR", "OUTCAR", "forces.txt")
    cmd += "tar czf - " + " ".join(f"{name}/{file}" for name in names for file in files)
    bundle = subprocess.check_output(["ssh", "-oBatchMode=yes", os.environ["VASP_HOST"], cmd], timeout=180)
    with (
        TemporaryDirectory(dir=ROOT) as tmp,
        tarfile.open(fileobj=BytesIO(bundle), mode="r:gz") as archive,
    ):
        for name in names:
            target = ROOT / name
            for file in files:
                raw = archive.extractfile(f"{name}/{file}").read()
                if (target / file).exists():
                    if (target / file).read_bytes() != raw:
                        raise ValueError(f"Unexpected {name}/{file}")
                else:
                    staged = Path(tmp) / file
                    staged.write_bytes(raw)
                    staged.rename(target / file)


def compare():
    collect()
    baseline = {
        r[0]: np.array(r[1:], float).reshape(2, 3)
        for r in (line.split() for line in (BASE / "xml_forces.tsv").read_text().splitlines())
    }
    samples = {}
    for t, name in records().items():
        old, new = BASE / name, ROOT / name
        if shifted(old / "POSCAR") != (new / "POSCAR").read_text():
            raise ValueError(f"{name}: wrong translation")
        for file in ("INCAR", "KPOINTS"):
            if (old / file).read_bytes() != (new / file).read_bytes():
                raise ValueError(f"{name}: changed {file}")
        f0, n0 = force(old, baseline[name])
        f1, n1 = force(new)
        if n0 != n1 or n1 != 5002:
            raise ValueError("different k-point grids")
        np.testing.assert_array_equal(grids(new / "OUTCAR"), [GRID, 2 * GRID, 4 * GRID])
        lattice = np.loadtxt(old / "POSCAR", skiprows=2, max_rows=3)
        initial = read_force_table(old / "OUTCAR", 2)[0]
        translated = read_force_table(new / "OUTCAR", 2)[0]
        delta = (translated - initial) @ np.linalg.inv(lattice) - SHIFT
        np.testing.assert_allclose((delta - np.rint(delta)) @ lattice, 0, atol=1.1e-5)
        samples[t] = np.stack([f0, f1])
        print(name, t, "force change (µeV/Å)", (f1 - f0) * 1e6)
    axes, _, (_, original, _) = load()
    odd = np.array([(samples[-h] - samples[h]) / 2 for h in (0.008, 0.024)])
    np.testing.assert_allclose(odd[:, 0], original[1, [1, 3]], atol=1e-12)
    diff = (odd[1] - 3 * odd[0]) / (4 * 0.008**3)
    print("Original and shifted (eV/Å⁴)", diff)
    print("Change", diff[1] - diff[0])
    before, after = sensitivity(original, axes, odd[:, 1] - odd[:, 0])
    print("Change in extrapolation gap (eV/Å⁴)", after - before)
    print("Relative change of xxxx gap", (after[0] - before[0]) / before[0])


if __name__ == "__main__":
    compare()
