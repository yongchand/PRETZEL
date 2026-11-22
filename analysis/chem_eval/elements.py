"""Covalent radii, and the one distance test that decides whether two atoms are bonded.

The evaluators are told not to read the CCD, so connectivity is perceived from the
coordinates. That is a stronger constraint than it sounds: without a component definition
there is no bond order, no formal charge, and no authoritative answer to "should these two
atoms be bonded" -- there is only how far apart the depositor put them.

Perception here is deliberately one-sided. Bonds are perceived in the **deposited**
structure only, and the resulting atom-name pairs are then measured in the prediction.
Perceiving separately in each would make the comparison circular: a model that pulled two
atoms 4 A apart would simply be found to have no bond there, and would score perfectly on
the bonds it did make. Deriving the bond list from the deposition means a bond the model
broke is still measured, and shows up as the 4 A outlier it is.
"""
from __future__ import annotations

__all__ = ["COVALENT_RADII", "METALS", "HYDROGEN", "covalent_radius", "bonded",
           "BOND_TOLERANCE_A"]

#: Cordero et al. (2008) covalent radii in angstrom, for the elements that occur in the
#: benchmark. An element absent from this table gets FALLBACK_RADIUS and is reported, so a
#: silent 0.0 can never make an atom bond to everything within 0.4 A.
COVALENT_RADII = {
    "H": 0.31, "D": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "NA": 1.66, "MG": 1.41, "AL": 1.21, "SI": 1.11, "P": 1.07, "S": 1.05, "CL": 1.02,
    "K": 2.03, "CA": 1.76, "MN": 1.61, "FE": 1.52, "CO": 1.50, "NI": 1.24, "CU": 1.32,
    "ZN": 1.22, "GA": 1.22, "AS": 1.19, "SE": 1.20, "BR": 1.20, "RU": 1.46, "PD": 1.39,
    "AG": 1.45, "CD": 1.44, "I": 1.39, "PT": 1.36, "AU": 1.36, "HG": 1.32, "PB": 1.46,
}
FALLBACK_RADIUS = 1.20

#: Coordination to a metal is not a covalent bond and does not have a covalent bond's
#: length. Excluded from every geometry check and counted separately, because a 2.1 A
#: Zn-N contact scored against a 1.47 A C-N band is a false failure, not a finding.
METALS = {"NA", "MG", "AL", "K", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "GA",
          "RU", "PD", "AG", "CD", "PT", "AU", "HG", "PB"}

HYDROGEN = {"H", "D"}

#: Slack added to the sum of covalent radii. 0.45 A is the usual choice and it holds here:
#: the longest bond that must be caught is a C-C single bond at 1.54 A against a 1.52 A
#: radius sum, and the shortest non-bonded contact that must be missed is a hydrogen bond
#: donor-acceptor pair at about 2.8 A against a 1.37 A radius sum for N...O. There is over
#: an angstrom of daylight between those two, so the exact value inside that range does not
#: change any bond list. The GT control run reports the count either side.
BOND_TOLERANCE_A = 0.45


def covalent_radius(element: str) -> float:
    return COVALENT_RADII.get(element.upper(), FALLBACK_RADIUS)


def bonded(e1: str, e2: str, d: float, tolerance: float = BOND_TOLERANCE_A) -> bool:
    """Are two atoms this far apart bonded, judged only by element and distance?

    The lower bound is as important as the upper one. Two heavy atoms closer than 0.7 A
    are not a very short bond; they are an atom that was modelled twice, or a prediction
    that collapsed, and admitting them as bonds puts a 0.3 A "C-C bond" into the
    distribution the reference band is supposed to be judged against.
    """
    if d < 0.70:
        return False
    return d <= covalent_radius(e1) + covalent_radius(e2) + tolerance
