"""Where the run's measurements live: CACHE/pretrained/prefix/runs (TRACKING_CACHE/full/...)."""

import os

from ... import settings

OUT = os.path.join(settings.CACHE, "pretrained", "prefix", "runs")


def out_path(*parts):
    """A path in the runs folder, its folders made."""
    p = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
