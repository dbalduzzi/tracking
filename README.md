# Weighing the World: How Physical Systems Can Hold Knowledge and Know

Code for the paper by David Balduzzi.

The paper proposes that knowledge is tracking and that knowing is intrinsic knowledge. An element that
updates by mixing what arrives with what it holds, new = held + gain × (arriving − held), as a moving average,
a coupled gated cell and an attention head do, has a built-in frame: its weight is a variable it computes (for
a head, its logit on a token), and its intrinsic prediction is the input at which a change of the weight moves
nothing (for a head, the input whose value equals the head's held value). The experiments measure when a
built-in centre comes to track a cause.

## Contents

- `tracking.ipynb` runs every experiment, draws the figures into `figs/`, prints a short summary per
  section (one line per claim, with the numbers behind it) and writes the full tables to `reports/`.
- `tracking/` holds one module per experiment (`exp1_induction.py` ... `exp8_twohop.py`), each with `run()`
  (compute what the cache lacks), `report()` (the full tables), `summary()` and, where the paper has one, a
  figure function; the experiments' code is in the subpackages.
- `jacframe/` is the numerical measurement of a frame (`jacframe.frame`), with run, cache, table and
  figure-style helpers.
- `reports/` holds the full tables as the saved notebook wrote them.

The modules keep the numbering of an earlier draft: code `exp2` is the paper's Experiment 3, `exp3` its
Experiment 7, `exp4` its Experiment 2, `exp5` its Experiment 4, `exp6` its Experiment 5, `exp7` its Experiment
8 and `exp8` its Experiment 6. The printed summaries and full tables use the code's numbers.

## Running

```
pip install -r requirements.txt
OMP_NUM_THREADS=1 jupyter notebook tracking.ipynb
```

The saved notebook read every result from the author's cache, `../tracking_cache/` (about 1 GB: the trained
networks and every result), which is not in this repository. Without it the notebook trains and measures
everything itself (times below). To execute it from the command line:

```
TRACKING_CACHE=../tracking_cache OMP_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace tracking.ipynb
```

Settings, read from the environment (the notebook's first cell sets the defaults):
- `TRACKING_CACHE`: the cache folder; results live in its `full/` (the paper's settings) or `fast/`
  subfolder. A result missing from the cache is computed, and the networks it needs trained;
  `JACFRAME_STRICT_CACHE=1` makes a missing result raise instead.
- `TRACKING_FAST=1`: a smoke test (one seed, short training, few test sequences) that runs the small
  networks end to end from an empty cache in under 20 minutes on two worker processes. Its numbers mean nothing; its reports go to
  `reports/fast/`.
- `TRACKING_PRETRAINED=1`: compute the missing results on pretrained models (Pythia-70m and -160m, Qwen2.5-0.5B).
  This downloads the models and datasets from the Hugging Face hub and takes hours. Off, the default, those
  sections report the cached results.
- `TRACKING_PROCS`: the most worker processes run at once (default 6).

Figures 6b and 7 are measured by scripts outside the notebook (`tracking/pretrained/prefix/` and
`tracking/qwen_reader/detection/`; each script's docstring gives its command). The notebook loads their results
from the cache.

## The experiments

| The paper's experiment | Paper | Figure | Code | Full tables | CPU hours from scratch |
|---|---|---|---|---|---|
| Schematics | §§3–4 | 1–3 | `schematics.py` | | seconds |
| 1. Induction heads in occurrence time | §6.1 | 4 | `exp1_induction.py`, `induction/` | `exp1_induction.txt` | 6.5 |
| 1, in Pythia and Qwen | §6.1 | 4 | `pretrained/` | `exp1_pretrained.txt` | 2, with the downloads |
| 1, attention and knowing come apart | §6.1 | 5 | `exp1_attention_knowing.py`, `induction/knowing.py`, `induction/shared.py` | `exp1_attention_knowing.txt` | 0.2 |
| 1, at the token before a repeated name | §6.1 | 6b | `exp1_prefix.py`, `pretrained/prefix/` | | 1.8 |
| 2. Not every centre tracks; weighing or selecting | §6.2 | 6 | `exp4_streams.py`, `streams/` | `exp4_streams.txt` | 5 |
| 2, a gated recurrent network | §6.2 | | `exp4_gru.py`, `streams/gru.py`, `streams/gru_frames.py` | `exp4_gru.txt` | 1 |
| 3. Attention as the optimal gain | §6.3 | | `exp2_calib.py`, `calib/` | `exp2_calib.txt` | 5 |
| 4. A reader built for the purpose | §6.3 | | `exp5_reader.py`, `reader/` (JAX) | `exp5_reader.txt` | 10 |
| 5. A pretrained reader | §6.3 | | `exp6_qwen_reader.py`, `qwen_reader/` | `exp6_qwen_reader.txt` | 7 |
| 5, on NQ-Swap | §6.3 | 7 | `exp6_nqswap.py`, `qwen_reader/nqswap.py` | `exp6_nqswap.txt` | 1.8 wall-clock, two workers of two threads |
| 5, detection in two readers | §6.3 | 7 | `exp6_detection.py`, `qwen_reader/detection/` | | 6.1, some parts not timed |
| 5, a bias on the document | §6.3 | | `exp6_open_weight.py`, `qwen_reader/open_weight.py` | `exp6_open_weight.txt` | 3.5 on two threads |
| 6. Explaining a chain of statements | §6.4 | 8 | `exp8_twohop.py`, `twohop/` | `exp8_twohop.txt` | 9 |
| 6, weighing, and understanding (repeated, noisy statements) | §6.4 | | `followups/noisy_twohop.py` | `followups/noisy_twohop.txt` | 0.9 per straight run, 1.7 per continued run (wall-clock, three workers) |
| 7. Signed combination: in-context regression | App. A.4 | 9 | `exp3_icl.py`, `calib/icl.py` | `exp3_icl.txt` | 1.3 |
| 8. When heads' frames compose | App. A.4 | | `exp7_compose.py`, `streams/frames.py` | `exp7_compose.txt` | 2.5 |
| 8, a weight, not a probe (the cued variant) | App. A.4 | | `followups/cued_compose.py`, `followups/cued_compose_report.py` | `followups/cued_compose.txt` | 0.2–0.3 training per seed; measuring not timed |

Times are CPU hours on an Apple M2 Pro, one thread per process unless stated; with six worker processes the wall-clock time
is about a sixth. With the cache, the whole notebook runs in under a minute. The two follow-ups of Experiments 6
and 8 are read from the cache only; run them from their modules. `exp6_qwen_reader` also computes a
repetition test the paper does not report; it is printed at the end of `reports/exp6_qwen_reader.txt`.

Shared code: `tracking/frames.py` (κ, the held value, the mixing lemma's deviation, the rule that classes a head
as weighing or selecting), `transformer.py` (the small transformer, with hooks to record each head, bias a logit
or patch a value), `taps.py` (the same hooks for Pythia and Qwen), `settings.py` (modes and the cache),
`reports.py` and `tables.py` (the printed output), `figures.py` and `schematics.py`.

## Symbols and code names

| Paper | Code | Meaning |
|---|---|---|
| trigger, occurrence time | `key`; occurrences `occ`, age | the token whose continuations an induction head looks up; time counted in its recurrences |
| H | `H`, `held`, `centre` | the held value: a head's average of the other tokens' values under its attention, renormalised |
| a_τ, a_j | `a_new`, `a_j`, `a` | the gain: a head's attention on the newest continuation (on token j) |
| μ | `mu`, `bias` | the weight: a bias on a head's logit |
| x̂ | `x_hat`, `centre_out`, `x_lin` | the intrinsic prediction, the centre |
| κ, κ_s | `kappa`, `k`, `ks` | tracking (Definitions 1 and 3), raw and with one fitted scale |
| κ_E | `kE`, `E`, `kappa_E` | κ of a head's centre measured through its value map (Definition 3); `cov` its coverage of the cause |
| ∂_u x_t, ∂_u x̂_t | `R`, `Rn`, `Rc`, `E` | the input's and the intrinsic prediction's response to a cause u, the acts clamped |
| ω | `omega` | the wander: how far the zeros at a probe's levels lie from its centre, in input spreads (a shared centre when ω < 1) |
| f, 1 − f; h̃ | `z`, `1 - z`; `n` | a gated recurrent unit's update gate and gain; its candidate |
| b | `b`, `level` | the bias added to the logits on the document's value token in every head and layer |
| fixed, noisy, drifting, alternating, no repeat | `stable`, `noisy`, `drift`, `alternate`, `antirep3` | Experiment 1's rules |
| the drifting stream, the oscillator | sources `A` (the walk), `B`; `N` the noise | Experiment 2's streams |

## Versions

Tested with Python 3.10.14, numpy 2.2.6, SciPy 1.15.3, PyTorch 2.10.0, JAX 0.6.0 (CPU) and matplotlib 3.10.8;
transformers 4.57.6 and scikit-learn 1.7.2 for the pretrained models; on macOS (Apple M2 Pro). Models and data
from Hugging Face, at the revisions the runs used: `Qwen/Qwen2.5-0.5B` `060db6499f32faf8b98477b0a26969ef7d8b9987`;
`allenai/OLMo-2-0425-1B` `a1847dff35000b4271fa70afc5db10fd29fedbdf`; `EleutherAI/pythia-70m-deduped` and
`pythia-160m-deduped` at the revisions named `step<N>` (final: `step143000`); `pminervini/NQ-Swap`
`3801dbf037c6f58b0e79246f2a8073ebe5656dad`.

## Citation

```
@article{balduzzi2026kn,
  title  = {Weighing the World: How Physical Systems Can Hold Knowledge and Know},
  author = {Balduzzi, David},
  year   = {2026}
}
```

## Licence

Code: MIT; see `LICENSE`.
