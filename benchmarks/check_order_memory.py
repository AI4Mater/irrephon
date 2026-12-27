"""Reproducible peak memory and off-mesh recovery for a short-range graphene model."""

import argparse
import json
import resource
import sys
from time import perf_counter

import numpy as np

from irrephon.derivatives.order import OrderMesh
from irrephon.derivatives.interpolate import OrderInterpolator
from .reproduce_order import bond_model, graphene


def peak():
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["dense", "blocked", "auto"], default="auto")
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--mesh", choices=["3x3", "2K", "K", "2x2"], default="3x3")
    parser.add_argument("--source", choices=["model", "analytic", "random"], default="analytic")
    args = parser.parse_args()
    k = np.array([[2, -1, 0], [1, 1, 0], [0, 0, 1]])
    mesh = {"3x3": np.diag([3, 3, 1]), "K": k, "2K": np.diag([2, 2, 1]) @ k, "2x2": np.diag([2, 2, 1])}[
        args.mesh
    ]
    c = graphene()
    start = perf_counter()
    model = OrderMesh(c, mesh, args.order)
    _, exact = bond_model(c, np.array([[0, 0, 0], [0, -1, 0], [-1, -1, 0]]), args.order)
    rng = np.random.default_rng(145)
    if args.source == "random":
        x = rng.normal(size=model.count)
    else:
        x = (
            model.project({o.indices: exact(o.points) for o in model.orbits}, cache_basis=False)
            if args.source == "model"
            else None
        )
    before = peak()
    ready = perf_counter()
    if args.source == "analytic":
        # The analytic model supplies symmetry-equivalent ordered tensors as views.
        class Ordered:
            def __init__(self):
                self.blocks = {}

            def __getitem__(self, key):
                canonical = tuple(sorted(key))
                if canonical not in self.blocks:
                    self.blocks[canonical] = exact(model.points[list(canonical)])
                return self.blocks[canonical].transpose(np.argsort(np.argsort(key, kind="stable")))

            def items(self):
                from irrephon.derivatives.order import _permutations

                for key in model.lookup:
                    for arm in _permutations(key):
                        yield arm, self[arm]

        obj = OrderInterpolator.from_tensors(model, Ordered(), backend=args.backend)
    else:
        obj = OrderInterpolator(model, x, backend=args.backend)
    built = perf_counter()
    q = rng.uniform(-0.5, 0.5, (args.order, 3))
    q[0] = -q[1:].sum(0)
    result = obj.tensor(q)
    if args.source != "random":
        np.testing.assert_allclose(result, exact(q), rtol=0, atol=1e-9)
    keys = [o.indices for o in model.orbits]
    err = max(
        abs(obj.tensor(model.points[list(key)]) - val).max()
        for key, val in (
            model.tensors(x, keys=keys, cache_basis=False)
            if x is not None
            else ((key, exact(model.points[list(key)])) for key in keys)
        )
    )
    if err > 1e-9:
        raise AssertionError(err)
    print(
        json.dumps(
            {
                "order": args.order,
                "mesh": args.mesh,
                "backend": obj.backend,
                "source": args.source,
                "parameters": model.count,
                "orbits": len(keys),
                "dense_elements": obj.dense_elements,
                "stored_elements": obj.blocks.size,
                "preparation_seconds": ready - start,
                "build_seconds": built - ready,
                "probe_seconds": perf_counter() - built,
                "peak_before_MiB": before,
                "peak_process_MiB": peak(),
                "max_mesh_error": float(err),
                "max_bond_error": None
                if args.source == "random"
                else float(abs(result - exact(q)).max()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
