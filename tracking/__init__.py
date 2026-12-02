"""Code for "Weighing the World: How Physical Systems Can Hold Knowledge and Know".

One module per experiment (exp1_induction ... exp8_twohop, numbered as in an earlier draft; README.md maps
them to the paper's experiments), each with run() (compute what the cache lacks), report() (the full tables behind
the paper's statements, which the notebook writes to reports/), summary() (the notebook's one line per claim)
and, where the paper has one, a figure function; the experiments' code is in the subpackages (induction,
pretrained, calib, streams, reader, qwen_reader, twohop). Shared: frames (κ, the held value, the mixing
lemma's check, weighing or selecting), transformer (the small transformer with recording and bias hooks), taps
(the same hooks for Pythia and Qwen), settings (modes and the cache), reports and tables (the printed output),
figures and schematics.
"""

import os

# the reader of Experiment 5 runs on the CPU, as the results did
os.environ.setdefault("JAX_PLATFORMS", "cpu")
