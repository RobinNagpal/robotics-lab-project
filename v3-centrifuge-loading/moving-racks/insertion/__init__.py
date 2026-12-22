"""The insertion model: training (JAX, Brax) and its NumPy runner for v3.

VERSION goes up whenever training changes; the Kaggle notebook checks it, so an old upload is caught at once.
1: the first run (21 Dec). 2: "let go" only near the bottom, new points, discount 0.995, stops by itself if
not learning (22 Dec).
"""

VERSION = 2
