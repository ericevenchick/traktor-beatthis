import os

import numpy as np
import pytest

from traktor_beatthis.audio import fixture
from traktor_beatthis.cli import detect


@pytest.mark.model
@pytest.mark.skipif(os.getenv("RUN_MODEL") != "1", reason="opt in with RUN_MODEL=1")
def test_real_model(tmp_path):
    truth = fixture(tmp_path)
    beats, downbeats = detect(truth["source"]["path"])
    for key, found in (("beats", beats), ("downbeats", downbeats)):
        # Disjoint 70 ms windows. Charge duplicate predictions as extras.
        offsets = []
        for t in truth[key]:
            error = min((abs(d - t) for d in found), default=float("inf"))
            if error <= 0.07:
                offsets.append(error * 1000)
        print(
            key,
            "matched",
            len(offsets),
            "missed",
            len(truth[key]) - len(offsets),
            "extra",
            len(found) - len(offsets),
            "median/p95/max ms",
            np.percentile(offsets, [50, 95, 100]) if offsets else "n/a",
        )
    assert beats, "No beats detected; inspect smoke metrics"
