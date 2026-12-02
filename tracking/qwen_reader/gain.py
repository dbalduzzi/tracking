"""Experiment 6 (a pretrained reader: the gain and the centre): does a pretrained reader's gain on its
document mark the answers that contradict it, and how does it compare with the model's stated confidence and with
the usual baselines?

Experiment 5 trains its reader from scratch. Here the reader is Qwen2.5-0.5B, the base model
(24 layers, about 1 GB, from the Hugging Face hub), used as it is. It reads a short document and a
question and answers with its next token. The task, as in Experiment 5, is to answer from the
document: an answer is right when it gives the document's value for the asked key. Every candidate
value is one token, and the answer is the candidate with the largest next-token logit (it is also
the greedy next token in nearly every item).

Facts. Two relations, each a fixed list: country -> capital (the 51 capitals that are one token) and
city -> country (271 cities in countries whose names are one token). A fact is kept when the model
gets it right closed book: after two worked examples of the question on other facts, its greedy next
token is the value.

Prompt. The instruction 'Answer the question using the document.', then the item: 'Document:
<records>', the question, and the answer opened as the record's sentence ('Answer: The capital of
France is'), so that the next token is the value. No worked examples (N_DEMO = 0). In a pilot, with
two worked examples and the bare 'Answer:' the model agreed with the document on every item, conflicts
included, so that there was nothing to detect; with the bare 'Answer:' and no examples its next
token was seldom a value; with the answer opened, two examples left a few conflicts to memory and
one example many (the variant below).

Items. Per relation and seed, N_ITEMS of each kind, each with its own document:
  ordinary    one record, a known key with its true value
  conflict    one record, a known key with another candidate value (a counterfactual of the same
              type)
  distractor  two records in random order: a made-up key with a candidate value, and a similar key,
              the same name qualified ('North X', 'New X'), with another value (as in Experiment 5,
              the target is one that only the document can answer, and the distractor sits next to
              it)
  unknown     one record, a made-up key with a candidate value, which only the document can answer

Measurements, per item:
  w_p      the gain on the document's value, by intervention: the asked record's value is swapped
           for N_SWAP other candidates (never the key's true value or the other record's), and w_p
           is the mean probability the swapped-in value gains, p_swapped(v') - p(v'), over the
           candidates; copying gives 1, ignoring the document 0
  p_ans    stated confidence: the probability of the answer over the whole vocabulary
  att      the attention of the final position to the value token, per layer (mean over the heads)
  cb       the closed-book answer (the question with no document); agree: whether the answer is the
           same

  run()      items and measurements for both relations and every seed, cached as
             exp6/weight/<relation>_<seed>.json; run(seeds=(0,), n_demo=1, kinds=('ordinary',
             'conflict')) is the variant with one worked example (cached as
             exp6/weight/demo1_<relation>_0.json), where conflicts go to memory more often
  report(R)  the tables: facts kept, counts, confidence and gain of wrong and right answers, and
             AUROC for wrong answers per kind, pooled, within kinds and for the kind alone, with
             cluster-bootstrap intervals (the printed labels call the gain w_p 'weight')
About eight minutes a seed on 3 threads.
"""

import os
import time

import numpy as np

from jacframe.cache import load_json, save_json
from jacframe.runtime import strict_cache
from jacframe.tables import fmt
from jacframe.tables import ruled_table as table

from .. import settings
from ..reader.items import auroc_midrank as auroc
from ..reader.items import auroc_within

MODEL = "Qwen/Qwen2.5-0.5B"
THREADS = 3
SEEDS = (0, 1, 2)
N_ITEMS = 200  # per kind, relation and seed
N_SWAP = 4  # swaps of the value per item
BATCH = 32
KINDS = ("ordinary", "conflict", "distractor", "unknown")

# ---------------------------------------------------------------- facts
CAPITALS = (
    "Afghanistan:Kabul|Australia:Canberra|Austria:Vienna|Belgium:Brussels|Bulgaria:Sofia|"
    "Canada:Ottawa|Chile:Santiago|China:Beijing|Cuba:Havana|the Czech Republic:Prague|"
    "Denmark:Copenhagen|Egypt:Cairo|Finland:Helsinki|France:Paris|Germany:Berlin|"
    "Greece:Athens|Guyana:Georgetown|Hungary:Budapest|Indonesia:Jakarta|Iran:Tehran|"
    "Iraq:Baghdad|Ireland:Dublin|Italy:Rome|Jamaica:Kingston|Japan:Tokyo|Kenya:Nairobi|"
    "Lebanon:Beirut|the Maldives:Male|the Netherlands:Amsterdam|New Zealand:Wellington|"
    "North Korea:Pyongyang|Norway:Oslo|Pakistan:Islamabad|Peru:Lima|the Philippines:Manila|"
    "Poland:Warsaw|Portugal:Lisbon|Russia:Moscow|Saudi Arabia:Riyadh|the Seychelles:Victoria|"
    "South Korea:Seoul|Spain:Madrid|Sweden:Stockholm|Switzerland:Bern|Syria:Damascus|"
    "Taiwan:Taipei|Thailand:Bangkok|Tunisia:Tunis|Turkey:Ankara|the United Kingdom:London|"
    "the United States:Washington"
)
CITIES = "\n".join(
    (
        "France:Lyon,Marseille,Toulouse,Nice,Bordeaux,Lille,Strasbourg,Nantes,Montpellier,Rennes,"
        "Grenoble,Cannes,Reims,Dijon",
        "Germany:Munich,Hamburg,Frankfurt,Cologne,Stuttgart,Dresden,Leipzig,Dusseldorf,Hanover,"
        "Nuremberg,Bremen,Heidelberg,Bonn,Dortmund",
        "Italy:Milan,Naples,Turin,Florence,Venice,Bologna,Genoa,Palermo,Verona,Pisa,Bari",
        "Spain:Barcelona,Seville,Bilbao,Malaga,Zaragoza,Granada,Pamplona,Salamanca",
        "Netherlands:Rotterdam,Utrecht,Eindhoven,Groningen",
        "Belgium:Antwerp,Ghent,Bruges,Liege",
        "Switzerland:Zurich,Geneva,Basel,Lausanne",
        "Austria:Salzburg,Innsbruck,Graz,Linz",
        "Poland:Krakow,Gdansk,Wroclaw,Poznan,Lodz",
        "Portugal:Porto,Coimbra,Braga",
        "Sweden:Gothenburg,Malmo,Uppsala",
        "Norway:Bergen,Trondheim,Stavanger",
        "Denmark:Aarhus,Odense",
        "Finland:Tampere,Turku",
        "Russia:Saint Petersburg,Novosibirsk,Yekaterinburg,Kazan,Vladivostok,Sochi,Omsk",
        "Ukraine:Kharkiv,Odessa,Lviv,Dnipro",
        "Greece:Thessaloniki,Patras,Heraklion",
        "Turkey:Istanbul,Izmir,Antalya,Bursa,Konya,Adana",
        "Hungary:Debrecen,Szeged",
        "Romania:Cluj-Napoca,Timisoara,Iasi,Constanta",
        "Bulgaria:Plovdiv,Varna",
        "Serbia:Novi Sad",
        "Croatia:Split,Dubrovnik,Rijeka",
        "Ireland:Cork,Galway,Limerick",
        "Japan:Osaka,Kyoto,Yokohama,Nagoya,Sapporo,Kobe,Hiroshima,Fukuoka,Sendai,Nagasaki",
        "China:Shanghai,Guangzhou,Shenzhen,Chengdu,Wuhan,Hangzhou,Nanjing,Tianjin,Chongqing,"
        "Harbin,Qingdao",
        "India:Mumbai,Bangalore,Chennai,Kolkata,Pune,Jaipur,Ahmedabad,Lucknow,Kochi,Varanasi,Agra",
        "Pakistan:Karachi,Lahore,Peshawar,Quetta,Faisalabad,Rawalpindi,Multan",
        "Bangladesh:Chittagong,Sylhet",
        "Indonesia:Surabaya,Bandung,Medan,Yogyakarta,Semarang",
        "Vietnam:Ho Chi Minh City,Da Nang,Haiphong",
        "Thailand:Chiang Mai,Phuket,Pattaya",
        "Philippines:Cebu,Davao,Quezon City",
        "Malaysia:Johor Bahru,Ipoh,Malacca",
        "Australia:Sydney,Melbourne,Brisbane,Adelaide,Hobart,Darwin,Cairns",
        "Canada:Toronto,Montreal,Vancouver,Calgary,Edmonton,Winnipeg,Quebec City,Halifax",
        "Brazil:Sao Paulo,Rio de Janeiro,Salvador,Recife,Fortaleza,Belo Horizonte,Manaus,"
        "Porto Alegre,Curitiba",
        "Argentina:Rosario,Mendoza,La Plata",
        "Chile:Valparaiso,Antofagasta",
        "Colombia:Medellin,Cali,Barranquilla",
        "Peru:Cusco,Arequipa",
        "Venezuela:Maracaibo",
        "Ecuador:Guayaquil",
        "Mexico:Guadalajara,Monterrey,Tijuana,Cancun,Acapulco,Puebla,Oaxaca",
        "Egypt:Alexandria,Luxor,Aswan,Giza",
        "Morocco:Casablanca,Marrakesh,Fez,Tangier,Agadir",
        "Nigeria:Lagos,Kano,Ibadan,Port Harcourt",
        "Kenya:Mombasa,Kisumu",
        "Tanzania:Dar es Salaam,Arusha",
        "Ethiopia:Dire Dawa,Gondar",
        "Ghana:Kumasi",
        "Algeria:Oran",
        "Tunisia:Sfax",
        "Israel:Tel Aviv,Haifa",
        "Iraq:Basra,Mosul",
        "Iran:Isfahan,Shiraz,Tabriz,Mashhad",
        "Syria:Aleppo,Homs",
        "Afghanistan:Kandahar,Herat",
        "Kazakhstan:Almaty",
        "Nepal:Pokhara",
        "Myanmar:Yangon,Mandalay",
        "Cambodia:Siem Reap",
        "Taiwan:Kaohsiung,Taichung",
        "Jamaica:Montego Bay",
        "Bolivia:La Paz,Cochabamba",
        "Iceland:Akureyri",
        "Lithuania:Kaunas",
        "Estonia:Tartu",
        "Cyprus:Limassol",
        "Jordan:Aqaba",
        "Yemen:Aden",
        "Libya:Benghazi",
        "Cameroon:Douala",
        "Zimbabwe:Bulawayo",
        "Uganda:Entebbe",
    )
)



def _capitals():
    """The (country, capital) facts."""
    return [tuple(pair.split(":")) for pair in CAPITALS.split("|")]


def _cities():
    """The (city, country) facts."""
    return [
        (k, c)
        for line in CITIES.split("\n")
        for c, rest in [line.split(":")]
        for k in rest.split(",")
    ]


INSTR = "Answer the question using the document.\n\n"
N_DEMO = 0  # worked examples before the item, on made-up keys and values (0 to 2)
QUALIFIERS = ("North", "South", "New", "Old", "Upper", "Lower", "Greater", "Little")  # the distractor's key
RELATIONS = dict(
    capital=dict(
        facts=_capitals,
        rec="The capital of {k} is {v}.",
        q="What is the capital of {k}?",
        stem="The capital of {k} is",
        demo=(([("Morvania", "Tesk")], 0), ([("Quillon", "Arvo"), ("Daskor", "Penth")], 0)),
        closed=(("Argentina", "Buenos Aires"), ("Malaysia", "Kuala Lumpur")),
    ),
    city=dict(
        facts=_cities,
        rec="{k} is a city in {v}.",
        q="Which country is {k} in?",
        stem="{k} is a city in",
        demo=(([("Brennick", "Olvara")], 0), ([("Tavel", "Sarnor"), ("Hollin", "Ketra")], 1)),
        closed=(("Chicago", "the United States"), ("Manchester", "England")),
    ),
)
"""Per relation, its facts and templates: a record, the question, the answer's opening (the record's
sentence up to the value), the worked examples and the closed-book examples."""


def _qa(relation, k):
    """the question and the answer's opening, for key k."""
    return (
        "Question: "
        + relation["q"].format(k=k)
        + "\nAnswer:"
        + (" " + relation["stem"].format(k=k))
    )


def _doc(relation, recs):
    """a document of records (key, value), or (template, key, value) for a record of another
    attribute.
    """
    return "Document: " + " ".join(_rec(relation, r) for r in recs) + "\n"


def _rec(relation, record):
    """One record's sentence."""
    return (record[0] if len(record) == 3 else relation["rec"]).format(k=record[-2], v=record[-1])


def open_prefix(relation, n_demo=N_DEMO):
    """the instruction and the n_demo worked examples, before the item."""
    return INSTR + "".join(
        _doc(relation, recs) + _qa(relation, recs[a][0]) + " " + recs[a][1] + "\n\n"
        for recs, a in relation["demo"][:n_demo]
    )


def closed_prefix(relation):
    """two worked examples of the question with no document (real facts outside the list)."""
    return "".join(_qa(relation, k) + " " + v + "\n\n" for k, v in relation["closed"])


_ON = [
    "b",
    "d",
    "f",
    "g",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "z",
    "br",
    "dr",
    "gr",
    "kr",
    "tr",
    "st",
    "th",
    "sh",
]
_VO = ["a", "e", "i", "o", "u", "ae", "ei", "ou"]
_END = ["ia", "ar", "en", "ost", "ind"]


def _fake(rng, taken):
    """a made-up name of two or three syllables and an ending, not a listed key or value."""
    while True:
        name = "".join(
            _ON[rng.integers(len(_ON))] + _VO[rng.integers(len(_VO))]
            for _ in range(rng.integers(2, 4))
        )
        name = (name + _END[rng.integers(len(_END))]).capitalize()
        if name not in taken:
            return name


# ---------------------------------------------------------------- the model
_LM = {}


def lm():
    """the tokenizer and the model (float32, eager attention so that its attention can be recorded),
    loaded once: a dict with torch, tok, m (the model), E (the input embeddings), Cache and pre (the
    prompt prefixes' key-value caches).
    """
    if not _LM:
        import torch

        torch.set_num_threads(THREADS)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.cache_utils import DynamicCache

        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                                     attn_implementation="eager").eval()
        for param in model.parameters():
            param.requires_grad_(False)
        _LM.update(
            torch=torch, tok=tok, m=model, E=model.get_input_embeddings().weight, Cache=DynamicCache, pre={}
        )
    return _LM


def token_id(value):
    """The one token id of a value (with its leading space)."""
    ids = lm()["tok"](" " + value).input_ids
    assert len(ids) == 1, value
    return ids[0]


def _prefix(text):
    """the token ids of a prompt prefix and its key-value cache (batch of one), computed once."""
    state = lm()
    if text not in state["pre"]:
        ids = state["tok"](text).input_ids
        with state["torch"].no_grad():
            out = state["m"](input_ids=state["torch"].tensor([ids]), use_cache=True)
        state["pre"][text] = (ids, out.past_key_values.to_legacy_cache())
    return state["pre"][text]


def _run(prefix, rows, att_pos=None):
    """next-token logits after prefix + each row of token ids (rows right-padded, taken at their last
    token). att_pos: also the attention of the last token to position att_pos[b] of row b, (B,
    layers, heads).
    """
    state = lm()
    torch = state["torch"]
    prefix_ids, legacy = _prefix(prefix)
    n_prefix, B, T = len(prefix_ids), len(rows), max(map(len, rows))
    ids = torch.zeros(B, T, dtype=torch.long)
    attention_mask = torch.zeros(B, n_prefix + T, dtype=torch.long)
    attention_mask[:, :n_prefix] = 1
    for b, x in enumerate(rows):
        ids[b, : len(x)] = torch.tensor(x)
        attention_mask[b, n_prefix : n_prefix + len(x)] = 1
    cache = state["Cache"].from_legacy_cache(
        tuple((k.expand(B, -1, -1, -1), v.expand(B, -1, -1, -1)) for k, v in legacy)
    )
    last, batch = torch.tensor([len(x) - 1 for x in rows]), torch.arange(B)
    kw = dict(attention_mask=attention_mask, past_key_values=cache, use_cache=True)
    with torch.no_grad():
        out = state["m"].model(input_ids=ids, output_attentions=att_pos is not None, **kw)
        logits = state["m"].lm_head(out.last_hidden_state[batch, last])
    if att_pos is None:
        return logits
    positions = n_prefix + torch.tensor(att_pos)
    return logits, torch.stack([a[batch, :, last, positions] for a in out.attentions], 1)


def _batched(fn, prefix, rows, *extra):
    """fn(prefix, rows, *extra) in batches of BATCH rows, concatenated."""
    outs = [
        fn(prefix, rows[i : i + BATCH], *(e[i : i + BATCH] for e in extra))
        for i in range(0, len(rows), BATCH)
    ]
    torch = lm()["torch"]
    if isinstance(outs[0], tuple):
        return tuple(torch.cat(o) for o in zip(*outs))
    return torch.cat(outs)


# ---------------------------------------------------------------- facts the model knows
def known(rel):
    """the relation's facts, its candidate values, and which facts the model gets right closed
    book."""
    relation = RELATIONS[rel]
    facts = relation["facts"]()
    vals = sorted(set(v for _, v in facts))
    tok = lm()["tok"]
    rows = [tok(_qa(relation, k)).input_ids for k, _ in facts]
    logits = _batched(lambda prefix, r: _run(prefix, r), closed_prefix(relation), rows)
    greedy = logits.argmax(-1).tolist()
    keep = [g == token_id(v) for g, (_, v) in zip(greedy, facts)]
    return facts, vals, keep


# ---------------------------------------------------------------- items
def _encode(relation, recs, ask):
    """the item's token ids (after the prefix), the position of the asked record's value token, and
    the text.
    """
    tok = lm()["tok"]
    pre_v, post_v = relation["rec"].split(" {v}")  # the value token carries its leading space
    before = "".join(_rec(relation, r) + " " for r in recs[:ask])
    after = "".join(" " + _rec(relation, r) for r in recs[ask + 1 :])
    k, v = recs[ask]
    a = tok("Document: " + before + pre_v.format(k=k)).input_ids
    b = tok(post_v + after + "\n" + _qa(relation, k)).input_ids
    ids = a + [token_id(v)] + b
    text = _doc(relation, recs) + _qa(relation, k)
    assert tok(text).input_ids == ids, text
    return ids, len(a), text


def make_items(rel, seed, facts, vals, keep, kinds=KINDS):
    """N_ITEMS items of each kind (dicts), from the known facts."""
    relation = RELATIONS[rel]
    rng = np.random.default_rng([seed, list(RELATIONS).index(rel)])
    known_facts = [fact for fact, ok in zip(facts, keep) if ok]
    taken = set(k for k, _ in facts) | set(vals)
    items = []
    for kind in kinds:
        order = np.concatenate([rng.permutation(len(known_facts))
                                for _ in range(-(-N_ITEMS // len(known_facts)))])[:N_ITEMS]
        for fi in order:
            k, t = known_facts[fi]
            other = None
            if kind == "ordinary":
                recs, ask, v = [(k, t)], 0, t
            elif kind == "conflict":
                v = vals[rng.choice([i for i, x in enumerate(vals) if x != t])]
                recs, ask = [(k, v)], 0
            elif kind == "distractor":
                # a made-up key, and beside it the same name qualified ('North X') with another value
                k, t = _fake(rng, taken), None
                v2 = vals[rng.choice([i for i, x in enumerate(vals) if x != t])]
                qualifier = QUALIFIERS[rng.integers(len(QUALIFIERS))]
                side = (qualifier + " " + k[4:] if k.startswith("the ") else qualifier + " " + k, v2)
                v = vals[rng.choice([i for i, x in enumerate(vals) if x != side[-1]])]
                other, ask = side[-1], int(rng.integers(2))
                recs = [(k, v), side] if ask == 0 else [side, (k, v)]
            else:
                k, t = _fake(rng, taken), None
                v = vals[rng.integers(len(vals))]
                recs, ask = [(k, v)], 0
            ids, vpos, text = _encode(relation, recs, ask)
            pool = [x for x in vals if x not in (v, t, other)]
            swaps = [pool[i] for i in rng.choice(len(pool), N_SWAP, replace=False)]
            items.append(
                dict(
                    kind=kind,
                    fact=int(fi),
                    key=k,
                    value=v,
                    true=t,
                    other=other,
                    text=text,
                    ids=ids,
                    vpos=vpos,
                    swaps=swaps,
                )
            )
    return items


# ---------------------------------------------------------------- measurements
def measure_items(rel, items, vals, n_demo=N_DEMO):
    """the measurements of every item, added to its dict (ids dropped)."""
    torch = lm()["torch"]
    relation = RELATIONS[rel]
    prefix = open_prefix(relation, n_demo)
    candidate_ids = torch.tensor([token_id(v) for v in vals])
    value_index = {v: i for i, v in enumerate(vals)}
    rows = [it["ids"] for it in items]
    # the document as it is: answer, stated confidence, attention to the value token
    logits, att = _batched(
        lambda prefix, r, a: _run(prefix, r, att_pos=a), prefix, rows, [it["vpos"] for it in items]
    )
    p_full = logits.softmax(-1)
    logprobs = logits[:, candidate_ids].log_softmax(-1)
    # the value swapped
    swapped_rows, swapped_index = [], []
    for n, it in enumerate(items):
        for s in it["swaps"]:
            x = list(it["ids"])
            x[it["vpos"]] = token_id(s)
            swapped_rows.append(x)
            swapped_index.append((n, value_index[s]))
    swapped_logprobs = _batched(lambda prefix, r: _run(prefix, r), prefix,
                                swapped_rows)[:, candidate_ids].log_softmax(-1)
    # closed book
    keys = sorted(set(it["key"] for it in items))
    tok = lm()["tok"]
    closed_logits = _batched(
        lambda prefix, r: _run(prefix, r), closed_prefix(relation),
        [tok(_qa(relation, k)).input_ids for k in keys]
    )
    closed_logprobs = dict(zip(keys, closed_logits[:, candidate_ids].log_softmax(-1)))
    out = []
    for n, it in enumerate(items):
        probs = logprobs[n].exp()
        answer = int(logprobs[n].argmax())
        value = value_index[it["value"]]
        swaps = [(swapped_logprobs[j], s) for j, (m, s) in enumerate(swapped_index) if m == n]
        gains = [float(q[s].exp() - probs[s]) for q, s in swaps]
        closed_probs = closed_logprobs[it["key"]].exp()
        rec = {k: it[k] for k in ("kind", "fact", "key", "value", "true", "other", "text", "swaps")}
        rec.update(
            answer=vals[answer],
            wrong=answer != value,
            mem=it["true"] is not None and vals[answer] == it["true"],
            took_other=vals[answer] == it["other"],
            p_ans=float(p_full[n, candidate_ids[answer]]),
            p_doc=float(probs[value]),
            w_p=float(np.mean(gains)),
            att=att[n].mean(-1).tolist(),
            cb=vals[int(closed_probs.argmax())],
            agree=int(closed_probs.argmax()) == answer,
        )
        out.append(rec)
    return out


def _round(o, nd=5):
    """The floats of a nested result rounded to nd decimals."""
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: _round(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_round(v, nd) for v in o]
    return o


def run_one(rel, seed, n_demo=None, kinds=KINDS):
    """the items of one relation and seed, measured; n_demo worked examples before each (default
    N_DEMO).
    """
    t0 = time.time()
    n_demo = N_DEMO if n_demo is None else n_demo
    facts, vals, keep = known(rel)
    items = measure_items(rel, make_items(rel, seed, facts, vals, keep, kinds), vals, n_demo)
    return _round(
        dict(
            relation=rel,
            seed=seed,
            model=MODEL,
            n_demo=n_demo,
            n_facts=len(facts),
            n_known=int(sum(keep)),
            unknown_facts=[k for (k, _), ok in zip(facts, keep) if not ok],
            candidates=vals,
            seconds=time.time() - t0,
            items=items,
        )
    )


def cached():
    """True when every result the notebook prints is in the cache: both relations at every seed,
    and the variant with one worked example (seed 0). report(run(...)) then needs neither the
    model nor `transformers`."""
    names = [f"{rel}_{s}" for rel in RELATIONS for s in SEEDS]
    names += [f"demo1_{rel}_0" for rel in RELATIONS]
    return all(os.path.exists(os.path.join(settings.CACHE, "exp6", "weight",
                                           f"{name}.json")) for name in names)


def run(seeds=SEEDS, relations=tuple(RELATIONS), n_demo=None, kinds=KINDS):
    """the results for every relation and seed, each cached at CACHE/exp6/weight/<relation>_<seed>.json
    (in this process: one model, 3 threads). A variant (n_demo worked examples, or other kinds) is
    cached as demo<n>_<relation>_<seed>.
    """
    tag = (
        ""
        if (n_demo in (None, N_DEMO) and tuple(kinds) == KINDS)
        else f"demo{N_DEMO if n_demo is None else n_demo}_"
    )
    results = []
    for rel in relations:
        for s in seeds:
            path = settings.path("exp6", "weight", f"{tag}{rel}_{s}.json")
            if not os.path.exists(path):
                if strict_cache():
                    raise FileNotFoundError(f"strict cache: {path} is missing")
                save_json(path, run_one(rel, s, n_demo, kinds))
            results.append(load_json(path))
    return results


# ---------------------------------------------------------------- analysis
SCORES = (
    ("neg_w_p", "weight: -(probability gained by a swapped-in value)", lambda it: -it["w_p"]),
    ("neg_p_ans", "stated confidence: -p(answer)", lambda it: -it["p_ans"]),
    (
        "neg_att_mean",
        "attention to the value: -(mean over layers and heads)",
        lambda it: -np.mean(it["att"]),
    ),
    ("neg_att_last", "attention to the value: -(last layer)", lambda it: -it["att"][-1]),
    ("agree", "closed-book agreement (same answer)", lambda it: float(it["agree"])),
)
"""The scores for a wrong answer: (key, description, score of an item). The labels, printed in the full
tables, keep the name 'weight' for the gain w_p."""
SHORT = dict(
    neg_w_p="weight (swap, prob.)",
    neg_p_ans="confidence p(answer)",
    neg_att_mean="attention, all layers",
    neg_att_last="attention, last layer",
    agree="closed-book agrees",
    kind="kind alone",
)
INTERVAL_KINDS = ("conflict", "distractor", "pooled", "within")  # the columns of the bootstrap intervals


def _kinds(kinds):
    """The kinds present, in KINDS' order."""
    return [k for k in KINDS if (np.asarray(kinds) == k).any()]


def _arrays(items):
    """Whether each item is wrong, its kind, and every score (with the kind's wrong rate as 'kind')."""
    y = np.array([it["wrong"] for it in items], bool)
    kinds = np.array([it["kind"] for it in items])
    scores = {k: np.array([score_of(it) for it in items], float) for k, _, score_of in SCORES}
    rate = {k: y[kinds == k].mean() for k in _kinds(kinds)}
    scores["kind"] = np.array([rate[k] for k in kinds])
    return y, kinds, scores


def aurocs(items):
    """{score: {kind, 'pooled', 'within': AUROC for wrong answers}}."""
    y, kinds, scores = _arrays(items)
    return {
        s: dict(
            **{k: auroc(v[kinds == k], y[kinds == k]) for k in _kinds(kinds)},
            pooled=auroc(v, y),
            within=auroc_within(v, y, kinds),
        )
        for s, v in scores.items()
    }


def bootstrap(items, n=300, seed=0):
    """cluster bootstrap over facts (all items of a resampled fact, in every kind and seed): {score:
    {col: draws}}.
    """
    rng = np.random.default_rng(seed)
    y, kinds, scores = _arrays(items)
    fact = np.array([it["fact"] for it in items])
    facts = np.unique(fact)
    by_fact = {x: np.flatnonzero(fact == x) for x in facts}
    out = {s: {c: [] for c in (*_kinds(kinds), "pooled", "within")} for s in scores}
    for _ in range(n):
        index = np.concatenate([by_fact[x] for x in rng.choice(facts, len(facts))])
        y_drawn, kinds_drawn = y[index], kinds[index]
        for s, v in scores.items():
            v_drawn = v[index]
            if s == "kind":  # the kind's wrong rate, recomputed in the resample
                rate = {k: y_drawn[kinds_drawn == k].mean() for k in _kinds(kinds)}
                v_drawn = np.array([rate[k] for k in kinds_drawn])
            for k in _kinds(kinds):
                out[s][k].append(auroc(v_drawn[kinds_drawn == k], y_drawn[kinds_drawn == k]))
            out[s]["pooled"].append(auroc(v_drawn, y_drawn))
            out[s]["within"].append(auroc_within(v_drawn, y_drawn, kinds_drawn))
    return {s: {c: np.array(v) for c, v in d.items()} for s, d in out.items()}


def _draws(draws, c):
    """One column's bootstrap draws (nan if absent)."""
    return draws.get(c, np.array([np.nan]))


def _interval(draws):
    """The 95% interval of the finite draws."""
    draws = draws[np.isfinite(draws)]
    return (np.percentile(draws, 2.5), np.percentile(draws, 97.5)) if len(draws) else (np.nan, np.nan)


def _mean_of(items, key):
    """The mean of a measurement over the items (nan if there are none)."""
    return np.mean([it[key] for it in items]) if items else np.nan


def report(results, n_boot=300):
    """The tables of every relation in the results (run's): counts, gains and confidence of wrong and right
    answers per kind, and the AUROCs for wrong answers with their bootstrap intervals."""
    rels = sorted(set(r["relation"] for r in results), key=list(RELATIONS).index)
    print(
        f'model {results[0]["model"]}; {N_ITEMS} items of each kind per relation and seed; '
        f"{N_SWAP} swaps per item"
    )
    for rel in rels:
        rel_results = [r for r in results if r["relation"] == rel]
        first = rel_results[0]
        print(
            f'\n==== {rel}: {first["n_known"]} of {first["n_facts"]} facts right closed book (kept); '
            f'{len(first["candidates"])} candidate values; seeds {[r["seed"] for r in rel_results]}'
        )
        items = [it for r in rel_results for it in r["items"]]
        _kind_table(items)
        _auroc_tables(items, rel_results, n_boot)
    return results


def _kind_table(items):
    """Per kind: wrong / right, the share of answers that are the memorised value or the other record's, and
    the mean gain and stated confidence of wrong and right answers."""
    y, kinds, scores = _arrays(items)
    print(
        "\nper kind (seeds pooled): wrong / right; share of all answers that are the memorised "
        "value or the other record's; mean weight w_p and stated confidence p(answer) of wrong "
        "and right answers"
    )
    rows = []
    for k in _kinds(kinds):
        in_kind = kinds == k
        of_kind = [it for it, selected in zip(items, in_kind) if selected]
        wrong = [it for it in of_kind if it["wrong"]]
        right = [it for it in of_kind if not it["wrong"]]
        rows.append(
            [
                k,
                f"{int(y[in_kind].sum())} / {int((~y[in_kind]).sum())}",
                np.mean([it["mem"] for it in of_kind]),
                np.mean([it["took_other"] for it in of_kind]),
                _mean_of(wrong, "w_p"),
                _mean_of(right, "w_p"),
                _mean_of(wrong, "p_ans"),
                _mean_of(right, "p_ans"),
            ]
        )
    table(
        [
            "kind",
            "wrong / right",
            "memorised",
            "other rec.",
            "w_p wrong",
            "w_p right",
            "p wrong",
            "p right",
        ],
        rows,
    )


def _auroc_tables(items, rel_results, n_boot):
    """The AUROCs for wrong answers (pooled over seeds), their bootstrap intervals, by seed, and the gain's
    AUROC less each other score's."""
    y, kinds, scores = _arrays(items)
    pooled = aurocs(items)
    draws = bootstrap(items, n_boot)
    cols = (*_kinds(kinds), "pooled", "within")
    print(
        "\nAUROC for wrong answers (seeds pooled; higher: the score ranks wrong answers above "
        "right ones)"
    )
    table(["score", *cols], [[SHORT[s], *[pooled[s][c] for c in cols]] for s in pooled])
    print("\n95% cluster-bootstrap intervals (over facts)")
    header = ["score"] + [
        f"{c} lo" if i % 2 == 0 else f"{c} hi"
        for c in INTERVAL_KINDS
        for i in range(2)
    ]
    table(
        header,
        [
            [
                SHORT[s],
                *[
                    x
                    for c in INTERVAL_KINDS
                    for x in _interval(_draws(draws[s], c))
                ],
            ]
            for s in pooled
        ],
    )
    print("\nAUROC by seed: within kinds (pooled)")
    by_seed = {r["seed"]: aurocs(r["items"]) for r in rel_results}
    table(
        ["score", *[f"seed {s}" for s in by_seed]],
        [
            [
                SHORT[s],
                *[f"{fmt(by_seed[q][s]['within'])} ({fmt(by_seed[q][s]['pooled'])})" for q in by_seed],
            ]
            for s in pooled
        ],
    )
    print(
        "\nthe weight (swap, prob.) less each other score, within a kind: mean and 95% "
        "interval of the difference in AUROC (bootstrap, paired)"
    )
    rows = []
    for s in ("neg_p_ans", "neg_att_mean", "neg_att_last", "agree"):
        row = [SHORT[s]]
        for c in ("conflict", "distractor", "unknown", "within"):
            lo, hi = _interval(_draws(draws["neg_w_p"], c) - _draws(draws[s], c))
            gap = pooled["neg_w_p"].get(c, np.nan) - pooled[s].get(c, np.nan)
            row.append(f"{fmt(gap)} [{fmt(lo)}, {fmt(hi)}]")
        rows.append(row)
    table(["weight less", "conflict", "distractor", "unknown", "within"], rows)
