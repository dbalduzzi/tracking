"""k12: the corpus (WikiText-2 and, if needed, WikiText-103 raw) downloaded into runs/wikitext (not shipped), detokenised
as the release does (tracking.pretrained.names._detokenise)."""

import os
import re

from ._store import out_path
from ..names import _detokenise

ROOT = out_path("wikitext", "x")[:-2]


def articles(config="wikitext-2-raw-v1", splits=("train", "validation", "test")):
    import pandas as pd
    from huggingface_hub import snapshot_download

    snapshot_download("Salesforce/wikitext", repo_type="dataset", allow_patterns=f"{config}/*", local_dir=ROOT)
    lines = []
    folder = os.path.join(ROOT, config)
    for split in splits:
        for f in sorted(os.listdir(folder)):
            if f.startswith(split + "-"):
                lines += list(pd.read_parquet(os.path.join(folder, f))["text"])
    out, current = [], []
    for line in lines:
        if re.match(r"^ = [^=].* = \n$", line):
            if current:
                out.append("".join(current))
            current = []
            continue
        if re.match(r"^ = = ", line) or not line.strip():
            continue
        current.append(line.strip() + "\n")
    if current:
        out.append("".join(current))
    return [_detokenise(a) for a in out]
