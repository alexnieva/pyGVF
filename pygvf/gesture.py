"""A gesture template (GVFGesture.h in GVFlib)."""
import numpy as np


class GVFGesture:
    """One recorded gesture: a sequence of observations, frames x dimensions.

    `label` names the gesture class it belongs to; several templates can share a
    label (for example five takes of the same gesture).
    """

    def __init__(self, input_dimensions=None, label=None):
        self.input_dimensions = input_dimensions
        self.label = label
        self._data = []

    @classmethod
    def from_array(cls, data, label=None):
        g = cls(label=label)
        g.set_template(data)
        return g

    def add_observation(self, observation):
        obs = np.asarray(observation, dtype=float).ravel()
        if self.input_dimensions is None:
            self.input_dimensions = len(obs)
        elif len(obs) != self.input_dimensions:
            raise ValueError(f"observation has {len(obs)} values, template has {self.input_dimensions}")
        self._data.append(obs)

    def set_template(self, data):
        arr = np.atleast_2d(np.asarray(data, dtype=float))
        self.input_dimensions = arr.shape[1]
        self._data = list(arr)

    def get_template(self):
        """The template as a (frames x dimensions) array."""
        return np.array(self._data, dtype=float)

    def get_template_length(self):
        return len(self._data)

    def get_initial_observation(self):
        return self._data[0]

    def clear(self):
        self._data = []

    def __len__(self):
        return len(self._data)
