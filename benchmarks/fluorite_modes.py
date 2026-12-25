"""Cartesian partners for cubic fluorite in Fu thesis Eq. 7.9 coordinates."""
import numpy as np


def partners(name, q):
    """Return tuples of 9 x d displacement matrices in Zr, O(+1/4), O(+3/4) order."""
    root2 = np.sqrt(2)
    # Include the physical site phases to convert Cartesian polarizations to cell phase.
    a, b = np.exp(2j * np.pi * q.sum() * np.array([.25, .75]))
    zr = np.kron(np.array([[1], [0], [0]]), np.eye(3))
    s = np.kron(np.array([[0], [a], [b]]), np.eye(3)) / root2
    d = np.kron(np.array([[0], [1j*a], [-1j*b]]), np.eye(3)) / root2
    x, y, z = np.eye(3)
    xy = np.column_stack([x, y])
    yx = xy[:, ::-1]
    plus, minus = (x+y)/root2, (x-y)/root2
    if name == "Γ":
        groups = {"T2g": (d,), "T1u": ((root2*zr-s)/np.sqrt(3),)}
    elif name == "L":
        axis = (-x+y+z)/np.sqrt(3)
        plane = np.column_stack([plus, np.cross(axis, plus)])
        even, odd = (s+d)/root2, (s-d)/root2
        groups = {"A1g": (even@axis,), "Eg": (even@plane,),
                  "A2u": (zr@axis, odd@axis), "Eu": (zr@plane, odd@plane)}
    elif name == "X":
        groups = {"A1g": (s@z,), "Eg": (s@xy,), "A2u": (zr@z,),
                  "B1u": (d@z,), "Eu": (zr@xy, -d@yx)}
    elif name == "A":
        groups = {"A1": (zr@minus, s@z, -d@minus), "B2": (zr@plus, -d@plus),
                  "A2": (s@plus,), "B1": (zr@z, -d@z, -s@minus)}
    elif name == "Δ":
        groups = {"A1": (zr@z, s@z), "B2": (d@z,), "E": (zr@xy, s@xy, d@yx)}
    elif name == "W":
        groups = {"A1": ((s@x-d@y)/root2,), "B1": (zr@z, (s@x+d@y)/root2),
                  "A2": ((s@y+d@x)/root2,), "B2": ((s@y-d@x)/root2,),
                  "E": (zr@xy, -np.column_stack([s@z, d@z]))}
    else:
        raise ValueError(name)
    return {key: [v.reshape(9, -1) for v in copies] for key, copies in groups.items()}
