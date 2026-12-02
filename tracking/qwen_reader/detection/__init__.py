"""The paper's Experiment 5 (code exp6): detection of answers that contradict the document in two readers against a
trained detector (Figure 7), and the frame of the reader's weight (Appendix C). Run during revision as "k13".

Models and data (Hugging Face; weights are not shipped):
  Qwen/Qwen2.5-0.5B          revision 060db6499f32faf8b98477b0a26969ef7d8b9987
  allenai/OLMo-2-0425-1B     revision a1847dff35000b4271fa70afc5db10fd29fedbdf
  pminervini/NQ-Swap         (dataset) revision 3801dbf037c6f58b0e79246f2a8073ebe5656dad

The per-item results ship in the cache, pretrained/reader_k13/runs/ (SCHEMA.md there); the notebook reads the
AUROCs from pretrained/reader_k13/auroc.json (exp6_detection.load). From the per-item results,
`exp6_detection.recompute()` (analyse.summary) recomputes every number of the run's summary (k13_summary.json)
without the models. To remeasure (needs transformers and the models; one thread; writes into the runs folder,
so point TRACKING_CACHE at a copy first):

  python -m tracking.qwen_reader.detection.frame_qwen select | run PART NPARTS [--f64]   (Part 1: the frame)
  python -m tracking.qwen_reader.detection.olmo weight | open | open_distractor | nqbuild | nqmeasure  (Part 2)
  python -m tracking.qwen_reader.detection.qwen_lookback                                 (Part 3: Lookback Lens)
  python -m tracking.qwen_reader.detection.analyse [part1|part2|part3|all] [OUT.json]    (the summary)

olmo.py sets gain.MODEL and nqswap.MODEL to OLMo when imported: run it in its own process, never from the
notebook.
"""
