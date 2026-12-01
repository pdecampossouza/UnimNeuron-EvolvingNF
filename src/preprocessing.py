"""Feature scaling that only uses samples already seen."""

import numpy as np


def causal_minmax(x):
    """Scale each row with the minimum and maximum of the rows up to and including it.

    The current row is part of the input the model sees before predicting, so using it
    does not leak future information. Constant columns stay at 0.
    """
    x = np.asarray(x, dtype=float)
    low = np.minimum.accumulate(x, axis=0)
    span = np.maximum.accumulate(x, axis=0) - low
    span[span == 0] = 1
    return (x - low) / span
