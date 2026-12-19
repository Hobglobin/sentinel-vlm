"""Template bank + fact-to-text generation.

Design rules that the evaluator depends on:
  * presence answers always start with "Yes" or "No";
  * dominant / comparison answers always start with the class display name;
  * urban/rural answers start with "Urban", "Peri-urban" or "Rural".
Every core question phrasing has a stable id. ~10% of core phrasings per type are
held out (never used in training) to test generalisation to unseen wordings.
Index 0 of each type is the canonical eval prompt and is always in-training.
"""
from __future__ import annotations

import random
import zlib

from .common import DFC_CLASSES, DFC_PHRASES, PRESENCE_THRESHOLD

PREFIXES = [
    "", "", "", "Looking at this scene, ", "Based on the multispectral data, ",
    "From the Sentinel-1 and Sentinel-2 observations, ", "In this patch, ", "Using the satellite data, ",
    "Considering the whole image, ", "Quick question: ", "Judging from the image, ", "For this tile, ",
]

Q = {
    "caption": [
        "Describe this image.", "Describe this satellite scene.", "Give a short description of this area.",
        "What does this patch show?", "Summarize the land cover in this image.", "Write a caption for this scene.",
        "Provide a brief description of the landscape.", "Characterize this Sentinel scene.",
        "What can you tell me about this area?", "Describe the land cover and conditions here.",
        "Caption this multispectral image.", "Give an overview of this tile.", "Explain what this image contains.",
        "Briefly describe the terrain and land use.", "What is visible in this patch?",
        "Describe this region in a few sentences.", "Produce a description of this image.",
        "Tell me about the landscape in this scene.", "Write a short summary of this satellite patch.",
        "How would you describe this area?", "Describe the surface types in this image.",
        "Give a concise description of the scene.", "What kind of place is this?",
        "Summarize what the sensors see here.", "Describe this scene for a land-cover report.",
        "Write one or two sentences describing this image.", "Give me a description of this location.",
        "Report on the land cover in this tile.", "What does the landscape look like here?",
        "Describe this 2.5 km patch.",
    ],
    "dominant": [
        "What is the dominant land cover in this image?", "Which land-cover class covers the most area?",
        "What is the main land cover here?", "Which class dominates this scene?",
        "What type of land cover is most common in this patch?", "What covers the largest part of this image?",
        "Name the predominant land-cover type.", "What is the primary surface type in this tile?",
        "Which land cover occupies most of the area?", "What is this area mostly covered by?",
        "Identify the dominant class.", "What is the majority land-cover class?",
        "Which category of land cover is most extensive here?", "What land cover prevails in this scene?",
        "Most of this image is what kind of land cover?", "What is the leading land-cover type in the patch?",
        "Which surface type takes up the biggest share of the image?", "What's the main class in this tile?",
        "Tell me the dominant land use or land cover.", "Which land-cover class is largest here?",
        "What best describes most of this area?", "Name the class covering the greatest area.",
        "What land cover dominates?", "What is the prevailing land cover?",
        "Which single class would you assign to this whole patch?", "What is the scene mostly made of?",
        "Which land-cover type is most widespread in this image?", "What is the principal land cover here?",
        "Mostly, what kind of land is this?", "What's the biggest land-cover class in this scene?",
    ],
    "list": [
        "Which land-cover classes are present in this image?", "List all land-cover types in this patch.",
        "What land-cover classes can be found here?", "Name every class that appears in this scene.",
        "What types of land cover does this image contain?", "Enumerate the land-cover classes present.",
        "Which classes occur in this tile?", "What kinds of land cover are in this area?",
        "List the land-cover categories visible in this image.", "What surface types are present here?",
        "Which land covers make up this scene?", "Give all land-cover labels for this image.",
        "What land-cover classes are represented in the patch?", "Name the land-cover types you can identify.",
        "Which categories of land cover appear here?", "List the classes found in this scene.",
        "What are all the land-cover types in this image?", "Tell me every land-cover class present.",
        "Which land-cover labels apply to this tile?", "What is this image composed of, class by class?",
    ],
    "presence": [
        "Is there any {c} in this image?", "Does this patch contain {c}?", "Is {c} present in this scene?",
        "Can you see {c} here?", "Does {c} appear in this image?", "Is any part of this area {c}?",
        "Are there areas of {c} in this tile?", "Does the scene include {c}?", "Is {c} found in this patch?",
        "Do you detect {c} in this image?", "Is there {c} anywhere in this scene?", "Does this area have {c}?",
        "Is some of this image covered by {c}?", "Can {c} be identified in this tile?",
        "Is {c} one of the land covers here?", "Does {c} occur in this image?", "Any {c} in this patch?",
        "Would you say this scene contains {c}?", "Is there a noticeable amount of {c} here?",
        "Does the image show {c}?", "Is {c} part of this landscape?", "Does this tile include any {c}?",
        "Is there {c} in this area?", "Are parts of this patch {c}?", "Do we have {c} in this scene?",
        "Is {c} visible in the image?", "Does any {c} appear in this tile?", "Is this area partly {c}?",
        "Does this scene feature {c}?", "Is {c} among the classes present?",
    ],
    "compare": [
        "Which covers more area, {a} or {b}?", "Is there more {a} or more {b} in this image?",
        "Between {a} and {b}, which is larger here?", "Which is more extensive: {a} or {b}?",
        "Does {a} or {b} occupy more of this patch?", "Which takes up more space, {a} or {b}?",
        "Of {a} and {b}, which covers a bigger share of the scene?", "Which is more common here, {a} or {b}?",
        "Compare {a} and {b}: which covers more?", "Is {a} or {b} more widespread in this tile?",
        "Which has the larger footprint in this image, {a} or {b}?", "More {a} or more {b}?",
        "Which dominates between {a} and {b}?", "Which class covers more ground, {a} or {b}?",
        "In this scene, is {a} or {b} more prevalent?", "Which is bigger in this patch: {a} or {b}?",
    ],
    "percent": [
        "Roughly what share of the image is {c}?", "Approximately how much of this patch is {c}?",
        "What fraction of the scene is covered by {c}?", "About what percentage of this area is {c}?",
        "How much of this tile does {c} cover?", "Estimate the proportion of {c} in this image.",
        "What portion of the patch is {c}?", "How extensive is {c} in this scene, in percent?",
        "Give a rough percentage for {c} here.", "What part of this area is occupied by {c}?",
        "How large is the share of {c}?", "What is the approximate coverage of {c}?",
        "How much {c} is in this image, roughly?", "Estimate the {c} coverage of this tile.",
        "What percentage of the land here is {c}?", "Roughly how much of the scene is {c}?",
    ],
    "urban": [
        "Is this an urban or a rural area?", "Would you describe this scene as urban or rural?",
        "Is this area built up or rural?", "Urban or rural?", "Is this patch in a city or in the countryside?",
        "How urbanized is this area?", "Does this look like an urban area or a rural one?",
        "Classify this scene as urban, peri-urban or rural.", "Is this a town or city, or open countryside?",
        "What is the settlement character of this area?", "Is the area mostly developed or undeveloped?",
        "Is this a rural landscape?", "Is this place urban?", "How developed is this patch?",
        "Is this scene rural, suburban or urban?",
    ],
    "season": [
        "In which season was this image acquired?", "What season does this scene show?",
        "When in the year was this patch observed?", "Which season is this?",
        "During which months was this image taken?", "What time of year does this image correspond to?",
        "Which part of the year was this acquired in?", "What is the acquisition season?",
        "Can you tell the season of this observation?", "Which quarter of the year is this from?",
        "What season were these observations made in?", "When was this scene captured, seasonally?",
    ],
}

HOLDOUT_FRAC = 0.10


def template_split(qtype: str, idx: int) -> str:
    """Deterministic held-out flag per core phrasing (index 0 always train)."""
    if idx == 0:
        return "train"
    h = zlib.crc32(f"{qtype}:{idx}".encode()) % 1000
    return "heldout" if h < HOLDOUT_FRAC * 1000 else "train"


def pick_q(rng: random.Random, qtype: str, split: str, **fmt) -> tuple[str, str]:
    """Return (question text, template id) drawn from the requested template split."""
    ids = [i for i in range(len(Q[qtype])) if split == "any" or template_split(qtype, i) == split]
    i = rng.choice(ids)
    p = rng.choice(PREFIXES)
    q = Q[qtype][i].format(**fmt)
    if p:
        q = p + q[0].lower() + q[1:]
    return q, f"{qtype}:{i}"


def canonical_q(qtype: str, **fmt) -> str:
    return Q[qtype][0].format(**fmt)


def n_templates() -> dict:
    return {k: len(v) for k, v in Q.items()} | {"surface_forms": sum(len(v) for v in Q.values()) * len(set(PREFIXES))}


# ---------------------------------------------------------------- answers
def pct5(x: float) -> int:
    return int(5 * round(100 * x / 5))


def pct_range(x: float) -> str:
    p = 100 * x
    if p < 5:
        return "Almost none, under 5%."
    if p < 10:
        return "A small share, between 5% and 10%."
    if p < 25:
        return "Between 10% and 25%."
    if p < 50:
        return "Between 25% and 50%."
    if p < 75:
        return "Between 50% and 75%."
    return "More than 75%."


def join_list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def present_classes(fr) -> list[int]:
    return [i for i in sorted(range(len(fr)), key=lambda i: -fr[i]) if fr[i] >= PRESENCE_THRESHOLD]


def urban_level(fr) -> str:
    u = fr[6]
    return "Urban" if u >= 0.30 else ("Peri-urban" if u >= 0.08 else "Rural")


def a_dominant(rng, fr) -> str:
    d = int(max(range(len(fr)), key=lambda i: fr[i]))
    name, p = DFC_CLASSES[d], pct5(fr[d])
    return rng.choice([
        f"{name}.", f"{name}, covering roughly {p}% of the scene.", f"{name} (about {p}%).",
        f"{name} is the dominant land cover, at around {p}% of the area.", f"{name}.",
    ])


def a_list(rng, fr) -> str:
    cls = present_classes(fr) or [int(max(range(len(fr)), key=lambda i: fr[i]))]
    names = [DFC_PHRASES[c] for c in cls]
    names[0] = names[0][0].upper() + names[0][1:]
    base = join_list(names)
    if rng.random() < 0.5 or len(cls) == 1:
        return base + "."
    return base + ", in decreasing order of area."


def a_presence(rng, fr, c) -> str:
    ph, p = DFC_PHRASES[c], pct5(fr[c])
    if fr[c] >= PRESENCE_THRESHOLD:
        return rng.choice([f"Yes.", f"Yes, about {p}% of the patch is {ph}.", f"Yes, {ph} is present.",
                           f"Yes, roughly {p}% of the area."])
    return rng.choice(["No.", f"No, there is no significant {ph} here.", f"No, {ph} is absent or negligible.",
                       "No, I don't see any."])


def a_compare(rng, fr, a, b) -> str:
    w, l = (a, b) if fr[a] >= fr[b] else (b, a)
    W = DFC_CLASSES[w]
    if fr[w] - fr[l] < 0.03:
        return rng.choice([f"{W}, but only marginally; the two cover similar areas.",
                           f"{W}, by a very small margin."])
    return rng.choice([f"{W}.", f"{W}, about {pct5(fr[w])}% versus {pct5(fr[l])}%.",
                       f"{W} covers more of the scene."])


def a_urban(rng, fr) -> str:
    lvl, p = urban_level(fr), pct5(fr[6])
    return {
        "Urban": rng.choice(["Urban.", f"Urban; built-up area covers about {p}% of the patch."]),
        "Peri-urban": rng.choice(["Peri-urban.", f"Peri-urban: some settlements (about {p}% built-up) "
                                                  "within a mostly non-urban landscape."]),
        "Rural": rng.choice(["Rural.", "Rural, with little or no built-up area."]),
    }[lvl]


def a_season(rng, season, months) -> str:
    S = season[0].upper() + season[1:]
    return rng.choice([f"{S} ({months}).", f"{S}, between {months.replace(' to ', ' and ')}.", f"{S}."])


def veg_phrase(ndvi: float) -> str:
    if ndvi < 0.15:
        return "very little vegetation"
    if ndvi < 0.35:
        return "sparse vegetation"
    if ndvi < 0.55:
        return "moderately dense vegetation"
    return "dense, healthy vegetation"


def sar_phrase(vv: float) -> str:
    if vv < -18:
        return "low radar backscatter, typical of smooth surfaces such as water or bare flat ground"
    if vv > -8:
        return "strong radar backscatter, typical of buildings or rough terrain"
    return "moderate radar backscatter"


def caption(rng, fr, facts: dict, season: tuple[str, str] | None) -> str:
    cls = present_classes(fr) or [int(max(range(len(fr)), key=lambda i: fr[i]))]
    d, p = cls[0], pct5(fr[cls[0]])
    s = [rng.choice([
        f"This scene is dominated by {DFC_PHRASES[d]} (about {p}%).",
        f"Most of the area is {DFC_PHRASES[d]}, roughly {p}% of the patch.",
        f"A landscape mainly covered by {DFC_PHRASES[d]}, around {p}% of the image.",
        f"{DFC_CLASSES[d]} makes up about {p}% of this tile.",
    ])]
    if len(cls) > 1:
        sec = [f"{DFC_PHRASES[c]} ({pct5(fr[c])}%)" for c in cls[1:4]]
        s.append(rng.choice([f"There is also {join_list(sec)}.", f"Smaller parts are {join_list(sec)}.",
                             f"It also contains {join_list(sec)}."]))
    extra = []
    if facts:
        extra.append(f"The spectral data indicate {veg_phrase(facts['ndvi_mean'])} "
                     f"(mean NDVI {facts['ndvi_mean']:.2f}).")
        extra.append(f"Sentinel-1 shows {sar_phrase(facts['vv_db_mean'])} (mean VV {facts['vv_db_mean']:.0f} dB).")
        if facts["water_px_share"] > 0.05 and 9 not in cls:
            extra.append("Some open water is visible in the optical bands.")
    if season:
        extra.append(f"The data were acquired in {season[0]} ({season[1]}).")
    rng.shuffle(extra)
    s += extra[: rng.randint(1, max(1, len(extra)))]
    return " ".join(s)


# ---------------------------------------------------------------- conversations
def _weighted_sample(rng, items, weights, k):
    items, weights, out = list(items), list(weights), []
    for _ in range(min(k, len(items))):
        i = rng.choices(range(len(items)), weights=weights)[0] if sum(weights) > 0 else rng.randrange(len(items))
        out.append(items.pop(i))
        weights.pop(i)
    return out


def build_qa(rng, fr, season, split: str, n_turns=(6, 8), n_pos=2, n_neg=2, no_ask=(),
             neg_weights=None) -> tuple[list[list[str]], list[str]]:
    """Return (turns, template_ids).

    n_pos / n_neg : presence questions with a Yes / No answer (no repeats).
    no_ask        : classes never asked about (e.g. savanna when it is treated as unlabeled).
    neg_weights   : per-class weights for choosing absent classes; weighting by how common a
                    class is gives harder negatives than uniform (which over-asks e.g. snow).
    """
    pres = [c for c in present_classes(fr) if c not in no_ask]
    absent = [c for c in range(len(fr)) if fr[c] < 0.01 and c not in no_ask]
    turns, tids = [], []

    def add(qtype, ans, **fmt):
        q, tid = pick_q(rng, qtype, split, **fmt)
        turns.append([q, ans])
        tids.append(tid)

    add("dominant", a_dominant(rng, fr))
    add("list", a_list(rng, fr))
    w = [1.0 if neg_weights is None else neg_weights[c] for c in absent]
    for c in rng.sample(pres, min(n_pos, len(pres))) + _weighted_sample(rng, absent, w, n_neg):
        add("presence", a_presence(rng, fr, c), c=DFC_PHRASES[c])
    optional = []
    if len(pres) >= 2:
        a, b = rng.sample(pres, 2)
        optional.append(("compare", a_compare(rng, fr, a, b), dict(a=DFC_PHRASES[a], b=DFC_PHRASES[b])))
    c = rng.choice(pres or [0])
    optional.append(("percent", pct_range(fr[c]), dict(c=DFC_PHRASES[c])))
    optional.append(("urban", a_urban(rng, fr), {}))
    if season:
        optional.append(("season", a_season(rng, *season), {}))
    rng.shuffle(optional)
    for qtype, ans, fmt in optional:
        if len(turns) >= rng.randint(*n_turns):
            break
        add(qtype, ans, **fmt)
    order = list(range(len(turns)))
    rng.shuffle(order)
    return [turns[i] for i in order], [tids[i] for i in order]


def build_caption(rng, fr, facts, season, split: str) -> tuple[list[list[str]], list[str]]:
    q, tid = pick_q(rng, "caption", split)
    return [[q, caption(rng, fr, facts, season)]], [tid]
