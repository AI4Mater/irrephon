"""Collect the four denser graphene jobs and compare signed force pairs."""

import json
import os
import re
import shlex
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .quartic_diagnosis import AMPLITUDES, estimate, load, read, stencil
from .quartic_gamma import BASE, STEPS

ROOT = BASE.parent / "gamma_quartic_k200"
REMOTE = "~/fu_graphene_cubic/gamma_quartic_k200/k4"


def collect(name):
    target = ROOT / name
    if target.exists():
        return
    directory = shlex.quote(name)
    cmd = (
        f"cd {REMOTE}/{directory} && grep -q 'Elapsed time (sec)' OUTCAR && "
        "tar czf - POSCAR INCAR KPOINTS OUTCAR"
    )
    # Keep the binary archive and XML fragment separate.
    archive = subprocess.check_output(["ssh", "-oBatchMode=yes", os.environ["VASP_HOST"], cmd], timeout=180)
    raw = subprocess.check_output(
        [
            "ssh",
            "-oBatchMode=yes",
            os.environ["VASP_HOST"],
            f"cd {REMOTE}/{directory} && grep -A2 'name=\"forces\"' vasprun.xml",
        ],
        timeout=40,
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "result"
        folder.mkdir()
        with tarfile.open(fileobj=BytesIO(archive), mode="r:gz") as bundle:
            for filename in ("POSCAR", "INCAR", "KPOINTS", "OUTCAR"):
                (folder / filename).write_bytes(bundle.extractfile(filename).read())
        (folder / "forces.txt").write_bytes(raw)
        folder.rename(target)


def force(folder, raw=None):
    path = folder / "OUTCAR"
    text = path.read_text()
    if (
        "EDIFF is reached" not in text
        or "Elapsed time (sec)" not in text
        or text.count("TOTAL-FORCE") != 1
    ):
        raise ValueError(f"{path}: incomplete static run")
    _, f, _, info = read(path)
    if raw is None:
        rows = re.findall(r"<v>(.*?)</v>", (folder / "forces.txt").read_text())
        raw = np.array([row.split() for row in rows], float)
    if raw.shape != (2, 3):
        raise ValueError("expected one static two-atom force block")
    np.testing.assert_allclose(raw, f, atol=5.1e-7, rtol=0)
    return (raw[0] - raw[1]) / 2, info["nkpts"]


def sensitivity(original, axes, delta):
    """Change only the two odd forces sampled in this controlled comparison."""
    updated = original.copy()
    updated[1, [1, 3]] += delta
    np.testing.assert_allclose(AMPLITUDES[[1, 3]], [0.008, 0.024])
    change = stencil(STEPS) @ (updated[1] - original[1])
    print("Third difference shifts by step (eV/Å⁴)", change)
    fits = []
    for steps in (STEPS, STEPS[:-1]):
        baseline = estimate(original, axes, steps)
        trial = estimate(updated, axes, steps)
        print(
            len(steps),
            "steps, original",
            baseline["coefficients"],
            "two pairs replaced",
            trial["coefficients"],
        )
        fits.append((baseline["coefficients"], trial["coefficients"]))
    before, after = np.subtract(*np.array(fits))
    print("Full minus short, original", before, "two pairs replaced", after)
    return before, after


def main():
    ROOT.mkdir(exist_ok=True)
    data = json.loads((BASE / "manifest.json").read_text())
    axis = np.array(data["measurements"][0]["directions"])[1, 0, 0, 0]
    old_forces = {
        line[0]: np.array(line[1:], float).reshape(2, 3)
        for line in (r.split() for r in (BASE / "xml_forces.tsv").read_text().splitlines())
    }
    samples = {}
    for record in data["records"]:
        u = np.asarray(record["shift"])[0, 0]
        t = round(u @ axis, 6)
        if abs(t) not in (0.008, 0.024):
            continue
        np.testing.assert_allclose(u, t * axis, atol=1e-12)
        name = record["id"]
        old, new = BASE / name, ROOT / name
        collect(name)
        for file, a, b in [
            ("POSCAR", "", ""),
            ("INCAR", "KPAR = 16", "KPAR = 4"),
            ("KPOINTS", "100 100 1", "200 200 1"),
        ]:
            if (old / file).read_text().replace(a, b) != (new / file).read_text():
                raise ValueError(f"{name}: unexpected {file}")
        f0, n0 = force(old, old_forces[name])
        f1, n1 = force(new)
        if (n0, n1) != (5002, 20002):
            raise ValueError("unexpected k-point counts")
        samples[t] = np.stack([f0, f1])
        print(name, t, "force change (µeV/Å)", 1e6 * (f1 - f0))

    def odd(t):
        return (samples[-t] - samples[t]) / 2

    h = 0.008
    if len(samples) != 4:
        raise ValueError("expected two signed pairs")
    result = (odd(0.024) - 3 * odd(h)) / (4 * h**3)
    print("100 and 200 third differences (eV/Å⁴)", result)
    print("Change", result[1] - result[0])
    print("Relative vector change", np.linalg.norm(result[1] - result[0]) / np.linalg.norm(result[0]))
    axes, _, (_, original, _) = load()
    paired = np.array([odd(h), odd(0.024)])
    np.testing.assert_allclose(paired[:, 0], original[1, [1, 3]], atol=1e-12)
    sensitivity(original, axes, paired[:, 1] - paired[:, 0])


if __name__ == "__main__":
    main()
