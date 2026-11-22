"""Distances, angles and dihedrals, in the sign convention the rest of the package assumes.

Nothing here knows what a peptide is. Every function takes plain coordinate arrays so the
same code measures a deposited structure and a prediction on identical terms -- which is
the whole point of the evaluators: a number is only evidence if the ground truth was put
through the same arithmetic.
"""
from __future__ import annotations

import numpy as np

__all__ = ["distance", "angle", "dihedral", "improper", "out_of_plane",
           "circular_deviation"]


def distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))


def angle(a, b, c) -> float:
    """The a-b-c angle in degrees, with *b* the vertex. Range 0-180."""
    u = np.asarray(a, float) - np.asarray(b, float)
    v = np.asarray(c, float) - np.asarray(b, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    cos = float(np.dot(u, v) / (nu * nv))
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, cos)))))


def dihedral(a, b, c, d) -> float:
    """The signed a-b-c-d torsion in degrees, IUPAC convention, range (-180, 180].

    Signed because the sign is the measurement in two of the checks that matter here: a
    disulfide's CB-SG-SG-CB is +90 or -90 and the two are different rotamers, and an
    L-amino acid's CA improper is negative where its D enantiomer's is positive. Folding
    the sign away would make a mirror-image residue look correct.
    """
    p = [np.asarray(x, float) for x in (a, b, c, d)]
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    n1 = np.linalg.norm(b1)
    if n1 == 0:
        return float("nan")
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    nv, nw = np.linalg.norm(v), np.linalg.norm(w)
    if nv == 0 or nw == 0:
        return float("nan")
    x = float(np.dot(v, w) / (nv * nw))
    y = float(np.dot(np.cross(b1, v), w) / (nv * nw))
    return float(np.degrees(np.arctan2(y, max(-1.0, min(1.0, x)))))


#: An improper torsion is the same arithmetic on four atoms that are not a chain. Named
#: separately so the call sites read as what they measure rather than as a torsion that
#: happens to have odd atoms.
improper = dihedral


def out_of_plane(apex, a, b, c) -> float:
    """How far *apex* sits off the plane of a, b, c, in angstrom.

    The planarity measure for an sp2 centre. Reported in angstrom rather than degrees
    because an amide nitrogen 0.1 A out of plane is the same defect whatever the
    substituent geometry around it, and the distance is directly comparable between a
    peptide bond and a guanidinium.
    """
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n)
    if ln == 0:
        return float("nan")
    return float(abs(np.dot(np.asarray(apex, float) - a, n / ln)))


def circular_deviation(value: float, target: float) -> float:
    """Degrees between two angles on the circle, always in [0, 180].

    Used wherever a torsion is compared to an ideal: omega is 180 and a value of -179 is
    2 degrees away from it, not 359.
    """
    d = abs((value - target + 180.0) % 360.0 - 180.0)
    return float(d)
