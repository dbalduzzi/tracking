"""Experiment 1 (induction heads) in pretrained models: the small networks' sequences written in words: each
of the 64 tokens of the small networks' vocabulary is replaced, per sequence, by a distinct random
lower-case word of one token (4 to 9 letters), after the prefix "Words:". The models never saw these rules,
so these runs measure the inductive bias their copying brings from pretraining.

`word_pool` is the tokenizer's pool of one-token words (cached under pretrained/words/), `word_map` a
per-sequence assignment of words to the 64 tokens, `to_words` a sequence in words.
"""

import json
import os

import numpy as np

from .. import settings
from ..induction import data as D


def word_pool(tok, name, n_max, seed=0):
    """The tokenizer's one-token words (a space and 4-9 lower-case letters, re-encoding to themselves),
    shuffled; cached, so that the same pool is used every time."""
    path = settings.path("pretrained", "words", f"{name}.json")
    if os.path.exists(path):
        with open(path) as file:
            return json.load(file)
    out = []
    for i in range(min(tok.vocab_size, 151643)):
        word = tok.decode([i])
        if (5 <= len(word) <= 10 and word[0] == " " and word[1:].isalpha() and word[1:].islower()
                and word[1:].isascii()):
            if tok(word).input_ids == [i]:
                out.append(i)
    rng = np.random.default_rng(seed)
    rng.shuffle(out)
    out = [int(i) for i in out[:n_max]]
    with open(path, "w") as file:
        json.dump(out, file)
    return out


def word_map(pool, rng):
    """A per-sequence map of the 64 abstract tokens to distinct words."""
    return np.array([pool[i] for i in rng.choice(len(pool), D.VOCAB, replace=False)])


def to_words(abstract, wmap, prefix):
    """The token ids of a sequence of abstract tokens written in words, after the prefix's ids."""
    return np.concatenate([np.array(prefix), wmap[np.asarray(abstract)]])


def optimal_coefficients(cond, n):
    """The optimal linear coefficients by age over n earlier continuations (Experiment 1's, from the cache),
    normalised to sum to one; None where not computed."""
    coefficients = settings.load("exp1/linear_weights", cond).get(str(n))
    return None if coefficients is None else np.array(coefficients) / np.sum(coefficients)
