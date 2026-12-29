"""The Gesture Variation Follower (GVF.h / GVF.cpp in GVFlib).

A particle filter that, at every frame, estimates which template is being
performed, how far through it the performer is (alignment, or phase), and how
the performance differs in speed (dynamics) and size (scalings).

Method: Caramiaux, Montecchio, Tanaka and Bevilacqua (2014), "Adaptive Gesture
Recognition with Variation Estimation for Interactive Systems", ACM TiiS 4 (4).
This is an independent Python implementation that follows the structure and
names of GVFlib (C++, ofxGVF repository). Differences from GVFlib:
  - Gaussian likelihood only; no rotations; no online segmentation.
  - Templates are interpolated linearly between frames (GVFlib: nearest frame).
  - Weights are kept in the log domain, so they cannot all underflow to zero.
  - Systematic resampling can select every particle (in GVFlib the first cannot).

Typical use:

    gvf = GVF(GVFConfig(input_dimensions=3), GVFParameters(tolerance=0.8), seed=0)
    gvf.set_state(GVFState.LEARNING)
    for take in templates:                  # each take: frames x dimensions
        gvf.start_gesture()
        for x in take: gvf.add_observation(x)
    gvf.set_state(GVFState.FOLLOWING)
    gvf.start_gesture()                     # at the start of each performed gesture
    for x in live:
        out = gvf.update(x)                 # GVFOutcomes
"""
import numpy as np

from .gesture import GVFGesture
from .utils import GVFConfig, GVFOutcomes, GVFParameters, GVFState


class GVF:

    def __init__(self, config=None, parameters=None, seed=None):
        self.config = config or GVFConfig()
        self.parameters = parameters or GVFParameters()
        self.rng = np.random.default_rng(seed)
        self.state = GVFState.CLEAR
        self.templates = []          # list of GVFGesture
        self._recording = None       # template being recorded in LEARNING
        self._origin = None
        self._prior_ready = False

    # ---- states -------------------------------------------------------------
    def set_state(self, state):
        if state == GVFState.CLEAR:
            self.clear()
        elif state == GVFState.FOLLOWING and not self.templates:
            raise RuntimeError("no templates: record or add some before following")
        self.state = state

    def get_state(self):
        return self.state

    def start_gesture(self):
        """LEARNING: begin a new template. FOLLOWING: restart tracking for a new gesture."""
        if self.state == GVFState.LEARNING:
            self._recording = GVFGesture(self.config.input_dimensions)
            self.templates.append(self._recording)
        elif self.state == GVFState.FOLLOWING:
            self.restart()

    def add_observation(self, observation):
        """LEARNING: append a frame to the template being recorded."""
        if self.state != GVFState.LEARNING or self._recording is None:
            raise RuntimeError("add_observation needs LEARNING and start_gesture() first")
        self._recording.add_observation(observation)

    # ---- templates ----------------------------------------------------------
    def add_gesture_template(self, gesture):
        if not isinstance(gesture, GVFGesture):
            gesture = GVFGesture.from_array(gesture)
        self.templates.append(gesture)
        if self.state == GVFState.CLEAR:
            self.state = GVFState.LEARNING

    def replace_gesture_template(self, gesture, index):
        self.templates[index] = gesture

    def remove_gesture_template(self, index):
        del self.templates[index]

    def remove_all_gesture_templates(self):
        self.templates = []

    def get_gesture_template(self, index):
        return self.templates[index]

    def get_all_gesture_templates(self):
        return self.templates

    def get_number_of_gesture_templates(self):
        return len(self.templates)

    def get_gesture_labels(self):
        """Label of each template (GVFlib: getGestureClasses)."""
        return [t.label if t.label is not None else i for i, t in enumerate(self.templates)]

    def clear(self):
        self.templates = []
        self._recording = None
        self._prior_ready = False
        self.state = GVFState.CLEAR

    # ---- following ----------------------------------------------------------
    def restart(self):
        """Spread the particles anew (GVFlib: initPrior), shared evenly among templates."""
        p = self.parameters
        n = p.number_particles
        d = self.templates[0].input_dimensions
        self._tmpl = []
        for t in self.templates:
            x = t.get_template()
            self._tmpl.append(x - x[0] if self.config.translate else x)
        self._lens = np.array([len(x) for x in self._tmpl])
        self.g = np.arange(n) % len(self._tmpl)
        self.phase = self.rng.uniform(*p.alignment_spreading, n)
        self.speed = self.rng.uniform(*p.dynamics_spreading, n)
        self.scale = self.rng.uniform(*p.scalings_spreading, (n, d))
        self.w = np.full(n, 1.0 / n)
        self._origin = None
        self._prior_ready = True

    def _template_at(self):
        out = np.empty((len(self.g), self._tmpl[0].shape[1]))
        for k, T in enumerate(self._tmpl):
            m = self.g == k
            if not m.any():
                continue
            pos = np.clip(self.phase[m], 0, 1) * (len(T) - 1)
            i0 = np.floor(pos).astype(int)
            i1 = np.minimum(i0 + 1, len(T) - 1)
            f = (pos - i0)[:, None]
            out[m] = (1 - f) * T[i0] + f * T[i1]
        return out

    def update(self, observation):
        """FOLLOWING: process one frame and return the current GVFOutcomes."""
        if self.state != GVFState.FOLLOWING:
            raise RuntimeError("update needs FOLLOWING")
        if not self._prior_ready:
            self.restart()
        p = self.parameters
        obs = np.asarray(observation, dtype=float).ravel()
        if self._origin is None:
            self._origin = obs.copy()
        y = obs - self._origin if self.config.translate else obs
        n = len(self.g)
        # prediction (GVFlib: updatePrior)
        self.speed += self.rng.normal(0, p.dynamics_sd, n)
        self.scale += self.rng.normal(0, p.scalings_sd, self.scale.shape)
        self.phase += self.speed / (self._lens[self.g] - 1) + self.rng.normal(0, p.alignment_sd, n)
        # likelihood and posterior (GVFlib: updateLikelihood, updatePosterior), in the log domain
        d2 = np.sum((y - self.scale * self._template_at()) ** 2, axis=1)
        logw = np.log(self.w + 1e-300) - 0.5 * d2 / p.tolerance ** 2
        logw -= logw.max()
        w = np.exp(logw)
        self.w = w / w.sum()
        # systematic resampling (GVFlib: resampleAccordingToWeights)
        threshold = p.resampling_threshold if p.resampling_threshold is not None else 0.5 * n
        if 1.0 / np.sum(self.w ** 2) < threshold:
            u = (self.rng.random() + np.arange(n)) / n
            idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), n - 1)
            self.g, self.phase, self.speed = self.g[idx], self.phase[idx], self.speed[idx]
            self.scale = self.scale[idx]
            self.w = np.full(n, 1.0 / n)
        return self.estimates()

    def estimates(self):
        """Weighted estimates per template (GVFlib: estimates)."""
        k_all = len(self._tmpl)
        lik = np.bincount(self.g, weights=self.w, minlength=k_all)
        align = np.full(k_all, np.nan)
        dyn = np.full(k_all, np.nan)
        scl = np.full((k_all, self.scale.shape[1]), np.nan)
        for k in range(k_all):
            m = self.g == k
            if m.any() and self.w[m].sum() > 0:
                wk = self.w[m] / self.w[m].sum()
                align[k] = wk @ self.phase[m]
                dyn[k] = wk @ self.speed[m]
                scl[k] = wk @ self.scale[m]
        return GVFOutcomes(likeliest_gesture=int(lik.argmax()), likelihoods=lik,
                           alignments=align, dynamics=dyn, scalings=scl)

    def get_particles_positions(self):
        """Per particle: template index, phase, speed, scales (GVFlib: getParticlesPositions)."""
        return np.column_stack([self.g, self.phase, self.speed, self.scale])
