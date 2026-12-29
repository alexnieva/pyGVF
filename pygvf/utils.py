"""Configuration, parameters, outcomes and states of the Gesture Variation Follower.

Mirrors GVFUtils.h of GVFlib (Caramiaux, in the ofxGVF repository), with Python
names. Differences are noted field by field.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np


class GVFState(Enum):
    """GVF's modes (GVF::GVFState in GVFlib)."""
    CLEAR = 0       # no templates; standby
    LEARNING = 1    # observations are recorded as templates
    FOLLOWING = 2   # observations are recognized and their variations tracked
    BYPASS = 3      # observations are ignored; templates are kept


@dataclass
class GVFConfig:
    """GVFConfig in GVFlib."""
    input_dimensions: int = 2
    translate: bool = True          # templates and input start at the origin (their first sample)
    segmentation: bool = False      # not implemented here (GVFlib: online segmentation)


@dataclass
class GVFParameters:
    """GVFParameters in GVFlib.

    All spreads are (min, max) of a uniform draw, where GVFlib uses (center, range).
    The *_sd values are standard deviations of the random walk per frame; GVFlib
    names them variances but uses them as standard deviations.
    """
    tolerance: float = 0.2                      # width of the Gaussian likelihood (sigma)
    number_particles: int = 1000
    resampling_threshold: Optional[int] = None  # resample when 1/sum(w^2) < this; None = half the particles
    alignment_sd: float = 0.001                 # phase noise per frame (GVFlib: alignmentVariance)
    dynamics_sd: float = 0.01                   # speed noise per frame (GVFlib: dynamicsVariance)
    scalings_sd: float = 0.01                   # scale noise per frame (GVFlib: scalingsVariance)
    alignment_spreading: Tuple[float, float] = (0.0, 0.1)   # initial phase
    dynamics_spreading: Tuple[float, float] = (0.3, 2.5)    # initial speed
    scalings_spreading: Tuple[float, float] = (0.6, 1.5)    # initial scale
    # Not implemented: distribution (Student's t), rotations, dimWeights, predictionSteps.


@dataclass
class GVFOutcomes:
    """GVFOutcomes in GVFlib: one entry per template."""
    likeliest_gesture: int = -1                  # index of the most probable template
    likelihoods: np.ndarray = field(default_factory=lambda: np.zeros(0))   # total particle weight per template
    alignments: np.ndarray = field(default_factory=lambda: np.zeros(0))    # phase in [0, 1] per template
    dynamics: np.ndarray = field(default_factory=lambda: np.zeros(0))      # speed per template
    scalings: np.ndarray = field(default_factory=lambda: np.zeros((0, 0))) # scale per template and dimension

    def by_label(self, labels: List) -> dict:
        """Sum the likelihoods of templates that share a label (several takes of one gesture)."""
        out = {}
        for lab, p in zip(labels, self.likelihoods):
            out[lab] = out.get(lab, 0.0) + float(p)
        return out
