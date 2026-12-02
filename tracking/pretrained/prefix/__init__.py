"""The paper's Experiment 1 at the token before a repeated name (Figure 6b), run during revision as "k12".

Models (Hugging Face; weights are not shipped): EleutherAI/pythia-70m-deduped and pythia-160m-deduped at the
checkpoints named step<N> (the revisions of those names), Qwen/Qwen2.5-0.5B at revision
060db6499f32faf8b98477b0a26969ef7d8b9987; corpus Salesforce/wikitext (wikitext-103-raw-v1, train).

The passages and every model's measurements ship in the cache, pretrained/prefix/runs/ (SCHEMA.md there); the
notebook reads the per-head summary pretrained/prefix/heads_natural.json (exp1_prefix.load).
`exp1_prefix.recompute()` recomputes it and the decision counts (k12_summary.json) from the measurements,
without the models. To remeasure (needs transformers and the models; one thread; writes into the runs folder,
so point TRACKING_CACHE at a copy first):

  python -m tracking.pretrained.prefix.contexts                      (the passages; downloads WikiText-103)
  python -m tracking.pretrained.prefix.measure <model> <rev> <set>   (pythia-70m|pythia-160m|qwen, step143000|main|stepN,
                                                                      natural|templated)
  python -m tracking.pretrained.prefix.analyse [OUT.json]            (the report and counts)
"""
