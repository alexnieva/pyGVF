"""pyGVF: a Python implementation of the Gesture Variation Follower (GVF).

Module layout mirrors GVFlib, the C++ library in Caramiaux's ofxGVF repository:

    pygvf.gvf      GVF.h / GVF.cpp     the particle filter
    pygvf.gesture  GVFGesture.h        a gesture template
    pygvf.utils    GVFUtils.h          configuration, parameters, outcomes, states

Additions with no counterpart in GVFlib:

    pygvf.segment     cut recordings into takes by a trigger signal (a button, a pressure sensor)
    pygvf.variations  controlled speed and scale changes for testing, and an early-recognition measure
"""
from .gesture import GVFGesture
from .gvf import GVF
from .utils import GVFConfig, GVFOutcomes, GVFParameters, GVFState

__version__ = "0.1.0"
__all__ = ["GVF", "GVFGesture", "GVFConfig", "GVFParameters", "GVFOutcomes", "GVFState"]
