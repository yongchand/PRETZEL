"""Chemical-validity evaluation for co-folded peptides.

Two evaluators sit on top of this package, and they answer different questions:

``standard_bond_lengths.py``
    Is every bond the right length? Each bond the deposition contains is measured in the
    deposition and again in the prediction, between the same two atoms.

``advanced_geometry.py``
    Is the molecule the right shape? Bond angles, the torsions that decide planarity and
    chirality, and whether the macrocycles are still closed.

Both are built on one rule, and it is worth stating once: **chemistry is perceived in the
deposited structure and measured in both.** What is a bond, which C-N bonds are amides,
which carbons are trigonal, which atoms form a ring -- all of it is decided from the
ground truth, and the prediction is then asked for those exact atoms. A prediction is never
allowed to re-perceive its own chemistry, because a model that breaks a bond would then be
found to have no bond to break.

The second rule follows from it: **every check is run on the deposition too**, and the
ground-truth pass rate is printed at the top of every report. These tolerances are wide
enough for a well-refined deposited structure to pass. If the ground-truth column is not
near 100%, the band is wrong and the model's column means nothing.
"""
from __future__ import annotations

__version__ = "0.1.0"
