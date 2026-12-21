#   Copyright 2025 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Generate the Wheaton (1977) alienation dataset from its published moments.

Wheaton, Muthén, Alwin and Summers (1977) published only a covariance matrix
of six variables for N = 932 respondents. The lavaan tutorial fits it from
that matrix (https://lavaan.ugent.be/tutorial/cov.html). This script builds
932 synthetic rows whose sample covariance (``ddof=1``) equals the published
matrix exactly and whose means are zero. Maximum likelihood on these rows
therefore reproduces lavaan's ``sample.cov`` fit, which rescales the matrix
by (N - 1) / N.

The rows are not the original survey responses; only their first two
moments are real.

Regenerate from the repository root with
``uv run python data/generate_wheaton.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ["anomia67", "powerless67", "anomia71", "powerless71", "education", "sei"]
LOWER = [
    [11.834],
    [6.947, 9.364],
    [6.819, 5.091, 12.532],
    [4.783, 5.028, 7.495, 9.986],
    [-3.839, -3.889, -3.841, -3.625, 9.610],
    [-21.899, -18.831, -21.748, -18.775, 35.522, 450.288],
]
N = 932


def published_cov() -> np.ndarray:
    """The published covariance matrix as a full symmetric array."""
    cov = np.zeros((len(NAMES), len(NAMES)))
    for i, row in enumerate(LOWER):
        cov[i, : len(row)] = row
    return cov + np.tril(cov, -1).T


def exact_moment_rows(cov: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Rows with zero mean and sample covariance (``ddof=1``) equal to *cov*."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, cov.shape[0]))
    z -= z.mean(axis=0)
    whiten = np.linalg.cholesky(np.cov(z, rowvar=False))
    z = z @ np.linalg.inv(whiten).T
    return z @ np.linalg.cholesky(cov).T


if __name__ == "__main__":
    rows = exact_moment_rows(published_cov(), N, seed=sum(map(ord, "Wheaton 1977")))
    frame = pd.DataFrame(rows, columns=NAMES)
    frame.to_csv(Path(__file__).parent / "wheaton_1977.csv", index=False)
