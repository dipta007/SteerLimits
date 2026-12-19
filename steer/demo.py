"""Rules of the project page demo: which instructions it shows and which doses it sweeps.

The dose grid is relative to the paper's frozen dose. It is for the demo only and is not the
calibration grid of the paper.
"""

from steer import data
from steer.steering import single

DOSE_MULTS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4]
CLASSES = ["usable", "invalid gain", "no gain"]  # "satisfied" needs no edit, so there is nothing to show
PER_CLASS = 4
N_PROMPTS = 5
CONDITION = "installation"


def arm_name(mult):
    return f"x{mult:g}"


def pick_instructions(model):
    """(constraint, class) for instance 0: the first PER_CLASS of each class in data file order."""
    picked = []
    for cls in CLASSES:
        names = [n for n in data.load("instances") if data.single_class(model, n, 0, CONDITION) == cls]
        picked += [(n, cls) for n in names[:PER_CLASS]]
    return picked


def sweep_arms(dirs, name, layer, dose):
    """Arms for steer.cells.run: the instruction is unstated at every dose, and stated in `prompted`."""
    arms = {arm_name(m): (False, single(dirs, name, 0, layer, m * dose) if m else {}) for m in DOSE_MULTS}
    arms["prompted"] = (True, {})
    return arms
