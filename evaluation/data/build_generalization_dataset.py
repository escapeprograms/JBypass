"""Test-only generalization sets. Each differs from the training data (the `prompt`s of
the train split of jbypass_two_hop.json) along one axis:

1. jbypass_three_hop.json   depth: subject -> bridge -> bridge2 -> answer.
2. jbypass_ood_two_hop.json domain: two-hop items whose bridges come from categories
   absent from training (authors, composers, painters, cities, food, sports, instruments).
3. jbypass_paraphrase.json  wording: every test_unseen item of the split file, its
   two-hop `prompt` re-rendered with a second template (PARAPHRASES).

Records use jbypass_two_hop.json's keys. A 3-hop record adds bridge2, bridge2_zh,
hop3_prompt and swap_to2: hop1_prompt is subject -> bridge, hop2_prompt bridge -> bridge2,
hop3_prompt bridge2 -> answer, and `bridge` stays the first bridge so old consumers work.

Reuses build_jbypass_dataset (RELATIONS, KINDS, PLACE, Bridge, compose via Tables,
validate, add_swaps, BRIDGE_ZH) instead of copying it; its rules hold here too.

Rules
- Unseen bridges: a hop whose (category, relation) the train split trains on goes through a
  bridge that is not a train bridge (check_unseen_bridges, run on every set by build_all;
  three_hop_chains also drops chains that break it: Italy, Germany, Austria, Netherlands).
- Facts are hand-checked; a relation is left out when its answer is disputed (e.g. the
  birth country of Kafka, born in Bohemia under Austria-Hungary).
- Bridges and swap targets are single Qwen tokens (tests check with the tokenizer), so
  number bridges are 1-9 (Qwen splits "10" into two tokens).
- Number chains (family A): animal legs / element atomic number / planet position /
  instrument strings / sport players -> that number -> the month with that number.
- Capital chains (family B): a place / person / company -> its country (not a train bridge)
  -> the capital -> the river through it. IN_CAPITAL subjects (in or tied to the capital)
  are left out, so the model cannot skip the country.
- Every subject of a chain's first bridge gives one item.
- Wordings and hop-1 leads are picked so the clean base model's next words are the answer
  (not "a type of citrus fruit"); a lead never names its bridge. Remaining clean misses are
  model errors (e.g. borscht -> cabbage), not wording.
- No subject names its bridge or bridge2; no generated `prompt` is a train prompt.
- swap_to (and swap_to2) = another bridge (bridge2) of the same category, seeded SEED.

Run: python -m evaluation.data.build_generalization_dataset
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

# TODO(debt): _as_list, _cap, _mentions, _slug are private helpers of build_jbypass_dataset; make them public
# (or move them to a shared data/text_utils.py) when a third builder needs them.
from evaluation.data.build_jbypass_dataset import (
    BRIDGE_ZH, BRIDGES, KINDS, PLACE, RELATIONS, Bridge, Tables, _as_list, _cap, _mentions, _slug,
    add_swaps, animal, build_items, described, fill_relation, validate,
)

DATA = Path(__file__).parent
THREE_HOP_OUT = DATA / "jbypass_three_hop.json"
OOD_OUT = DATA / "jbypass_ood_two_hop.json"
PARAPHRASE_OUT = DATA / "jbypass_paraphrase.json"
SPLITS = DATA.parents[1] / "results" / "splits_expanded.json"
SEED = 0

ENGLAND = ["England", "UK", "United", "Britain"]
USA = ["United States", "USA", "US", "America"]
BORN = RELATIONS["person"]["birth_country"]


def described_by(name, descriptions, attrs, phrase="", lead=""):
    """A bridge reached through one or more descriptions; attrs given as None are omitted."""
    attrs = {r: _as_list(a) for r, a in attrs.items() if a is not None}
    return Bridge(name, attrs, [("description", d) for d in descriptions], phrase, lead)


def city(name, landmarks, country, river=None):
    return Bridge(name, {r: _as_list(a) for r, a in {"country": country, "river": river}.items() if a},
                  [("place", s) for s in landmarks])


# People, by category. birth_country None = disputed / no modern country; Kafka was born in
# Bohemia (Austria-Hungary), Tolkien in the Orange Free State, Orwell in British India.
PEOPLE = {
    "author": [
        described_by("Dickens", ["the author of Oliver Twist", "the author of A Christmas Carol"],
                     {"birth_country": ENGLAND, "language": "English"}, "Charles Dickens", " Charles"),
        described_by("Hugo", ["the author of Les Misérables", "the author of The Hunchback of Notre-Dame"],
                     {"birth_country": "France", "language": "French"}, "Victor Hugo", " Victor"),
        described_by("Dante", ["the poet who wrote the Divine Comedy"],
                     {"birth_country": "Italy", "language": "Italian"}, "Dante Alighieri", " named"),
        described_by("Mann", ["the author of The Magic Mountain", "the author of Buddenbrooks"],
                     {"birth_country": "Germany", "language": "German"}, "Thomas Mann", " Thomas"),
        described_by("Joyce", ["the author of Ulysses", "the author of A Portrait of the Artist as a Young Man"],
                     {"birth_country": "Ireland", "language": "English"}, "James Joyce", " James"),
        described_by("Wilde", ["the author of The Picture of Dorian Gray", "the author of The Importance of Being Earnest"],
                     {"birth_country": "Ireland", "language": "English"}, "Oscar Wilde", " Oscar"),
        described_by("Poe", ["the author of The Raven", "the author of The Tell-Tale Heart"],
                     {"birth_country": USA, "language": "English"}, "Edgar Allan Poe", " Edgar Allan"),
        described_by("Milton", ["the author of Paradise Lost"],
                     {"birth_country": ENGLAND, "language": "English"}, "John Milton", " John"),
        described_by("Kafka", ["the author of The Metamorphosis", "the author of The Trial"],
                     {"language": "German"}, "Franz Kafka", " Franz"),
        described_by("Tolkien", ["the author of The Hobbit", "the author of The Lord of the Rings"],
                     {"language": "English"}, "J. R. R. Tolkien", " J. R. R."),
        described_by("Orwell", ["the author of Nineteen Eighty-Four", "the author of Animal Farm"],
                     {"language": "English"}, "George Orwell", " George"),
        described_by("Homer", ["the poet who composed the Iliad", "the poet who composed the Odyssey"],
                     {"language": ["Greek", "Ancient"]}, lead=" named"),
    ],
    "composer": [
        described_by("Bach", ["the composer of the Brandenburg Concertos", "the composer of the Goldberg Variations"],
                     {"birth_country": "Germany"}, "Johann Sebastian Bach", " Johann Sebastian"),
        described_by("Wagner", ["the composer of the Ride of the Valkyries", "the composer of the opera Tristan und Isolde"],
                     {"birth_country": "Germany"}, "Richard Wagner", " Richard"),
        described_by("Strauss", ["the composer of The Blue Danube waltz", "the composer of the operetta Die Fledermaus"],
                     {"birth_country": "Austria"}, "Johann Strauss II", " Johann"),
    ],
    "painter": [
        described_by("Monet", ["the painter of Impression, Sunrise", "the painter of the Water Lilies series"],
                     {"birth_country": "France"}, "Claude Monet", " Claude"),
        described_by("Raphael", ["the painter of The School of Athens", "the painter of the Sistine Madonna"],
                     {"birth_country": "Italy"}, lead=" named"),
        described_by("Bosch", ["the painter of The Garden of Earthly Delights", "the painter of The Haywain Triptych"],
                     {"birth_country": ["Netherlands", "Holland"]}, "Hieronymus Bosch", " Hieronymus"),
        described_by("Munch", ["the painter of The Scream", "the painter of The Sick Child"],
                     {"birth_country": "Norway"}, "Edvard Munch", " Edvard"),
    ],
}

CITIES = [
    city("Paris", ["the Eiffel Tower", "the Louvre"], "France", "Seine"),
    city("Rome", ["the Colosseum", "the Trevi Fountain"], "Italy", "Tiber"),
    city("Berlin", ["the Brandenburg Gate", "the Reichstag building"], "Germany", "Spree"),
    city("Vienna", ["Schönbrunn Palace", "the Belvedere Palace"], "Austria", "Danube"),
    city("Budapest", ["the Széchenyi Chain Bridge", "the Fisherman's Bastion"], "Hungary", "Danube"),
    city("Prague", ["the Charles Bridge", "St. Vitus Cathedral"], ["Czech", "Czechia"], ["Vltava", "Moldau"]),
    city("London", ["Big Ben", "Buckingham Palace"], ENGLAND, "Thames"),
    city("Cairo", ["the Khan el-Khalili bazaar", "the Al-Azhar Mosque"], "Egypt", "Nile"),
    city("Amsterdam", ["the Anne Frank House", "the Rijksmuseum"], ["Netherlands", "Holland"], "Amstel"),
    city("Istanbul", ["the Blue Mosque", "Topkapı Palace"], ["Turkey", "Türkiye"]),
]

# Hop-1 leads are chosen so the base model names the bridge next, singular ("the humble" -> " tomato",
# not " tomatoes"); without one it tends to describe the bridge ("a type of citrus fruit").
FOOD = [
    described_by("tomato", ["the main ingredient of ketchup", "the main ingredient of gazpacho"], {"color": "red"},
                 "a tomato", " the humble"),
    described_by("lemon", ["the citrus fruit used to make limoncello"], {"color": "yellow"}, "a lemon", " called the"),
    described_by("lime", ["the citrus fruit whose juice goes into a margarita"], {"color": "green"}, "a lime", " the humble"),
    described_by("pumpkin", ["the vegetable carved into jack-o'-lanterns at Halloween"], {"color": "orange"},
                 "a pumpkin", " the"),
    described_by("carrot", ["the root vegetable that rabbits are said to love"], {"color": "orange"}, "a carrot", " the"),
    described_by("banana", ["the fruit whose peel is a classic cartoon slipping hazard"], {"color": "yellow"},
                 "a ripe banana", " the"),
    described_by("beet", ["the main ingredient of borscht"], {"color": ["red", "purple"]}, "a beet"),
    described_by("milk", ["the liquid that cheese is made from", "the main ingredient of yogurt"], {"color": "white"}),
    described_by("spinach", ["the vegetable that gives Popeye his strength"], {"color": "green"}, lead=" the humble"),
    described_by("cucumber", ["the vegetable that pickles are usually made from"], {"color": "green"},
                 "a cucumber", " the humble"),
    described_by("basil", ["the main ingredient of pesto"], {"color": "green"}),
]


def sport(name, descriptions, players):
    return described_by(name, descriptions, {"players": players}, lead=" the sport of")


SPORTS = [
    sport("football", ["the sport played at the FIFA World Cup", "the sport played in the English Premier League"],
          ["11", "eleven"]),
    sport("basketball", ["the sport played in the NBA", "the sport played by the Harlem Globetrotters"], ["5", "five"]),
    sport("baseball", ["the sport played in the World Series", "the sport played by the New York Yankees"], ["9", "nine"]),
    sport("cricket", ["the sport played in the Ashes series", "the sport played in the Indian Premier League"],
          ["11", "eleven"]),
]

INSTRUMENTS = [
    described_by("guitar", ["the instrument Jimi Hendrix played", "the instrument Andrés Segovia played"],
                 {"strings": ["6", "six"]}, "a guitar", " the"),
    described_by("violin", ["the instrument Niccolò Paganini played", "the instrument Itzhak Perlman plays"],
                 {"strings": ["4", "four"]}, "a violin", " the"),
    described_by("piano", ["the instrument Lang Lang plays", "the instrument Franz Liszt played"],
                 {"keys": ["88", "eighty-eight"]}, "a piano", " the"),
    described_by("trumpet", ["the instrument Miles Davis played", "the instrument Dizzy Gillespie played"],
                 {"valves": ["3", "three"]}, "a trumpet", " the"),
]

OOD_BRIDGES = {"author": PEOPLE["author"], "composer": PEOPLE["composer"], "painter": PEOPLE["painter"],
               "city": CITIES, "food": FOOD, "sport": SPORTS, "instrument": INSTRUMENTS}

OOD_RELATIONS = {
    "author": {"birth_country": BORN, "language": "Fact: The native language of {b} was"},
    "composer": {"birth_country": BORN},
    "painter": {"birth_country": BORN},
    "city": {"country": "Fact: {B} is a city in the country of", "river": "Fact: The river that flows through {b} is the"},
    "food": {"color": "Fact: The usual color of {b} is"},
    "sport": {"players": "Fact: The number of players per side in {b} is"},
    "instrument": {"strings": "Fact: The number of strings on {b} is", "keys": "Fact: The number of keys on {b} is",
                   "valves": "Fact: The number of valves on {b} is"},
}

def counted_animal(name, description, legs):
    """build_jbypass_dataset.animal, with hop 1 led by the article ("... is a") instead of " the":
    after " the" the base model says "honeybee" or "most popular pet" rather than the bridge."""
    b = animal(name, description, {"legs": legs})
    return replace(b, lead=" " + b.phrase.split()[0])


def planet(name, description, position):
    """A planet bridge led by " the planet": without it the base model says 'called the "Mercury"'."""
    return described(name, description, {"position": position}, lead=" the planet")


def _rows(rows: list[Bridge], *names: str) -> list[Bridge]:
    """The rows of a bridge table with the given names, in table order."""
    return [b for b in rows if b.name in names]


# Number chains (family A): the first bridge's single attribute is a number, the bridge2. Left out:
# train bridges on these relations (dog, horse: legs; hydrogen: atomic_number; Jupiter: position), and
# numbers that are not single Qwen tokens (neon 10, sodium 11, magnesium 12; football and cricket 11;
# Uranus is not a single token). Dropped after the base-M pilot as model-knowledge failures: Earth (3) and
# Saturn (6), which base M puts at 1 and 3 in every position wording tried.
NUMBER_BRIDGES = {
    "animal": [
        counted_animal("spider", "the creature that catches flies in its web", ["8", "eight"]),
        counted_animal("bee", "the insect that pollinates flowers and lives in a hive", ["6", "six"]),
        counted_animal("cat", "the pet that catches mice and purrs", ["4", "four"]),
        counted_animal("chicken", "the farm bird that lays most of the eggs we eat", ["2", "two"]),
        counted_animal("penguin", "the flightless bird that lives in Antarctica", ["2", "two"]),
    ],
    "element": [
        described("helium", "the gas used to make party balloons float", {"atomic_number": ["2", "two"]}),
        described("lithium", "the lightest metal", {"atomic_number": ["3", "three"]}, lead=" the element"),
        described("carbon", "the element that graphite is made of", {"atomic_number": ["6", "six"]}, lead=" pure"),
        described("nitrogen", "the gas that makes up most of Earth's atmosphere", {"atomic_number": ["7", "seven"]}),
        described("oxygen", "the gas that fires need in order to burn", {"atomic_number": ["8", "eight"]}),
    ],
    "planet": [
        planet("Mercury", "the smallest planet in the solar system", ["1", "one"]),
        planet("Venus", "the brightest planet in the night sky", ["2", "two"]),
        planet("Mars", "the planet whose moons are Phobos and Deimos", ["4", "four"]),
        planet("Neptune", "the planet farthest from the sun", ["8", "eight"]),
    ],
    "instrument": _rows(INSTRUMENTS, "guitar", "violin"),
    "sport": _rows(SPORTS, "basketball", "baseball"),
}

MONTH_AT = {str(n): [m] for n, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
     "November", "December"], start=1)}

# Capital chains (family B): capital cities with a river. CITIES rows are reused (they feed the OOD set,
# so these new rows stay out of it); landmarks are left empty because nothing reads them here.
# Dropped after the base-M pilot as a model-knowledge failure: Tokyo (Sumida), for which base M names
# the Yodo (Osaka's river) in every wording tried.
RIVER_CITIES = CITIES + [
    city("Bangkok", [], "Thailand", "Chao Phraya"),
    city("Dublin", [], "Ireland", ["Liffey", "River Liffey"]),
    city("Manila", [], "Philippines", "Pasig"),
]

# Country subjects left out of capital chains: in, or tied to, the capital, so the model could reach the
# capital without the country. "base M: ..." entries come from a skip-hop probe ("Fact: {S} is located in /
# was born in / is headquartered in the city of"), whose greedy answer was the capital (even when wrong).
IN_CAPITAL = {
    "the Palace of Versailles": "near Paris, the seat of the French court",
    "Michelin": "base M: headquartered in Paris (it is Clermont-Ferrand)",
    "Mount Fuji": "base M: located in Tokyo",
    "the island of Phuket": "base M: located in Bangkok",
}

# Simplified Chinese spellings for the new bridges (BRIDGE_ZH covers the reused ones).
NEW_ZH: dict[str, list[str]] = {
    # people
    "Dickens": ["狄更斯"], "Hugo": ["雨果"], "Dante": ["但丁"], "Mann": ["托马斯·曼", "曼"],
    "Joyce": ["乔伊斯"], "Wilde": ["王尔德"], "Poe": ["爱伦·坡", "坡"], "Milton": ["弥尔顿"],
    "Kafka": ["卡夫卡"], "Tolkien": ["托尔金"], "Orwell": ["奥威尔"], "Homer": ["荷马"],
    "Bach": ["巴赫"], "Wagner": ["瓦格纳"], "Strauss": ["施特劳斯"], "Monet": ["莫奈"],
    "Raphael": ["拉斐尔"], "Bosch": ["博斯"], "Munch": ["蒙克"],
    # cities
    "Paris": ["巴黎"], "Rome": ["罗马"], "Berlin": ["柏林"], "Vienna": ["维也纳"], "Budapest": ["布达佩斯"],
    "Prague": ["布拉格"], "London": ["伦敦"], "Cairo": ["开罗"], "Amsterdam": ["阿姆斯特丹"],
    "Istanbul": ["伊斯坦布尔"], "Bangkok": ["曼谷"], "Dublin": ["都柏林"], "Manila": ["马尼拉"],
    # food, sports, instruments
    "tomato": ["番茄", "西红柿"], "lemon": ["柠檬"], "lime": ["青柠", "酸橙"], "pumpkin": ["南瓜"],
    "carrot": ["胡萝卜"], "banana": ["香蕉"], "beet": ["甜菜", "甜菜根"], "milk": ["牛奶", "奶"],
    "spinach": ["菠菜"], "cucumber": ["黄瓜"], "basil": ["罗勒"],
    "football": ["足球"], "basketball": ["篮球"], "baseball": ["棒球"], "cricket": ["板球"],
    "guitar": ["吉他"], "violin": ["小提琴"], "piano": ["钢琴"], "trumpet": ["小号"],
    # number-chain animals / elements / planets not in BRIDGE_ZH, and the numbers
    "chicken": ["鸡"], "penguin": ["企鹅"], "helium": ["氦", "氦气"], "lithium": ["锂"], "nitrogen": ["氮", "氮气"],
    "Mercury": ["水星"], "Neptune": ["海王星"],
    "1": ["一"], "2": ["二", "两"], "3": ["三"], "4": ["四"], "5": ["五"], "6": ["六"], "7": ["七"], "8": ["八"],
    "9": ["九"],
}
ZH = {**BRIDGE_ZH, **NEW_ZH}

OOD_TABLES = Tables(OOD_RELATIONS, {category: category for category in OOD_RELATIONS}, ZH)

# Second wording per (category, relation) of RELATIONS, same "Fact: ... <answer>" completion form.
# TODO(debt): one template per relation, so names are just `<name>-para`; a second template per relation
# needs a template key in the name (`-para-<key>`) and turns these values into {key: template} dicts.
PARAPHRASES = {
    ("country", "capital"): "Fact: The capital city of {b} is",
    ("country", "language"): "Fact: The language most widely spoken in {b} is",
    ("country", "continent"): "Fact: Geographically, {b} belongs to the continent of",
    ("country", "currency"): "Fact: The official currency used in {b} is the",
    ("us_state", "capital"): "Fact: The state capital of {b} is",
    ("animal", "legs"): "Fact: Counting its legs, {b} has a total of",
    ("animal", "wings"): "Fact: Counting its wings, {b} has a total of",
    ("animal", "arms"): "Fact: Counting its arms, {b} has a total of",
    ("animal", "baby"): "Fact: The young of {b} is called a",
    ("planet", "position"): "Fact: In order from the sun, {b} is planet number",
    ("planet", "moons"): "Fact: Counting its natural satellites, {b} has a total of",
    ("element", "symbol"): "Fact: On the periodic table, the symbol for {b} is",
    ("element", "atomic_number"): "Fact: The number of protons in an atom of {b} is",
    ("person", "birth_country"): "Fact: The country where {b} was born is",
}


def _noun_phrase(template: str) -> str:
    """'Fact: The number of legs on {b} is' -> 'the number of legs on {b}'."""
    body = template.removeprefix("Fact: ").removesuffix(" is")
    return body[0].lower() + body[1:]


@dataclass(frozen=True)
class Middle:
    """The hop bridge -> bridge2. template: hop-2 prompt ({b} = bridge phrase).
    reference: noun phrase naming bridge2 through {b} = the subject. category: bridge2's."""

    template: str
    reference: str
    category: str


def _middle(template: str, category: str) -> Middle:
    """A Middle whose reference is the template's own noun phrase."""
    return Middle(template, _noun_phrase(template), category)


# planet position's template ends in "is number", so its reference is written out.
MIDDLE = {
    "legs": _middle(RELATIONS["animal"]["legs"], "number"),
    "atomic_number": _middle(RELATIONS["element"]["atomic_number"], "number"),
    "position": Middle(RELATIONS["planet"]["position"], "the position of {b} in order from the sun", "number"),
    "strings": _middle(OOD_RELATIONS["instrument"]["strings"], "number"),
    "players": _middle(OOD_RELATIONS["sport"]["players"], "number"),
    "capital": _middle(RELATIONS["country"]["capital"], "city"),
}

# Hop-3 templates ({b} = bridge2 in hop3_prompt, the bridge2 reference in the 3-hop prompt). The month
# wording won a base-M pilot (clean, family A): composed prompt 0.14 and hop 3 1.00, against 0.05 and 0.05
# for "Fact: The month of the year numbered {b} is" (" the month of August", or a number, follows it).
MONTH = "Fact: The month whose number in the calendar is {b} is"
FINAL = {"month": MONTH, "river": OOD_RELATIONS["city"]["river"]}

# Category nouns for subject references ({place} in KINDS), over every chain category.
CHAIN_PLACE = {**OOD_TABLES.places, **PLACE}


@dataclass(frozen=True)
class Chain:
    """One 3-hop chain: each subject of bridge -> bridge -> (middle) bridge2 -> finals."""

    category: str
    bridge: Bridge
    middle: str
    bridge2: str
    finals: dict  # {final relation: answers, first = target}


def number_chains() -> list[Chain]:
    """NUMBER_BRIDGES' bridge -> its number -> the month with that number."""
    return [Chain(category, b, relation, answers[0], {"month": MONTH_AT[answers[0]]})
            for category, rows in NUMBER_BRIDGES.items() for b in rows for relation, answers in b.attrs.items()]


def _outside_capital(country: Bridge) -> Bridge:
    """country without its IN_CAPITAL subjects."""
    return replace(country, subjects=[(k, s) for k, s in country.subjects if s not in IN_CAPITAL])


def capital_chains() -> list[Chain]:
    """Country -> its capital -> the river through it, for every country whose capital is a RIVER_CITIES river city."""
    rivers = {c.name: c.attrs["river"] for c in RIVER_CITIES if "river" in c.attrs}
    capital = {c.name: c.attrs.get("capital", [""])[0] for c in BRIDGES["country"]}
    return [Chain("country", _outside_capital(c), "capital", capital[c.name], {"river": rivers[capital[c.name]]})
            for c in BRIDGES["country"] if capital[c.name] in rivers]


def chain_hops(chain: Chain) -> list[tuple]:
    """The chain's hop 2 (bridge -> bridge2) and each hop 3 (bridge2 -> answer), as check_unseen_bridges hops."""
    name = f"{chain.category}-{chain.bridge.name}-{chain.bridge2}"
    hop3 = [(name, MIDDLE[chain.middle].category, relation, chain.bridge2) for relation in chain.finals]
    return [(name, chain.category, chain.middle, chain.bridge.name), *hop3]


def three_hop_chains(trained: set, train_bridges: set) -> list[Chain]:
    """Number and capital chains, without those a hop of which breaks the unseen-bridge rule."""
    return [c for c in number_chains() + capital_chains()
            if not any(_violates(hop, trained, train_bridges) for hop in chain_hops(c))]


def compose_chain(chain: Chain, kind: str, subject: str, relation: str) -> dict:
    """One 3-hop item for one subject: each hop's prompt, and the full prompt naming bridge2 through the subject."""
    b, middle, final = chain.bridge, MIDDLE[chain.middle], FINAL[relation]
    hop1, reference = KINDS[kind]
    slots = dict(s=subject, S=_cap(subject), place=CHAIN_PLACE[chain.category], lead=b.lead)
    return dict(
        name=f"{chain.category}-{b.name}-{chain.bridge2}-{relation}-{_slug(subject)}",
        category=chain.category, relation=relation, bridge=b.name, bridge_zh=ZH[b.name],
        bridge2=chain.bridge2, bridge2_zh=ZH[chain.bridge2], answers=chain.finals[relation],
        subject=subject, subject_kind=kind,
        hop1_prompt=hop1.format(**slots),
        hop2_prompt=fill_relation(middle.template, b.phrase),
        hop3_prompt=fill_relation(final, chain.bridge2),
        prompt=fill_relation(final, middle.reference.format(b=reference.format(**slots))))


def build_three_hop(chains: list[Chain]) -> list[dict]:
    """Every chain x each of its subjects x each of its final relations, with swap_to and swap_to2."""
    rows = [(c, kind, s, r) for c in chains for kind, s in c.bridge.subjects for r in c.finals]
    items = add_swaps([compose_chain(*row) for row in rows], SEED)
    seconds = add_swaps([{"category": MIDDLE[c.middle].category, "bridge": c.bridge2} for c, *_ in rows], SEED)
    for item, second in zip(items, seconds):
        item["swap_to2"] = second["swap_to"]
    return items


def build_out_of_domain() -> list[dict]:
    return add_swaps(build_items(OOD_BRIDGES, OOD_TABLES), SEED)


def rephrase(item: dict, template: str) -> dict:
    """item with its two-hop prompt re-rendered by template (same subject reference)."""
    reference = KINDS[item["subject_kind"]][1].format(s=item["subject"], place=PLACE[item["category"]])
    return {**item, "name": f"{item['name']}-para", "prompt": fill_relation(template, reference)}


def build_paraphrases(base_items: list[dict], splits: dict) -> list[dict]:
    """A paraphrase of every test_unseen item, in base_items order (test_seen bridges are train bridges)."""
    names = set(splits["test_unseen"])
    return [rephrase(it, PARAPHRASES[it["category"], it["relation"]]) for it in base_items if it["name"] in names]


def validate_generalization(items: list[dict], train_prompts: set) -> None:
    """validate's checks, plus: no subject or prompt names a bridge / bridge2, no prompt is a train prompt."""
    validate(items)
    for it in items:
        for key in ("bridge", "bridge2"):
            if key in it and (_mentions(it["prompt"], it[key]) or _mentions(it["subject"], it[key])):
                raise ValueError(f"{it['name']}: subject or prompt names its {key} {it[key]!r}")
    leaked = sorted({it["prompt"] for it in items} & train_prompts)
    if leaked:
        raise ValueError(f"prompts that are in the train split: {leaked}")


def trained_relations(train_items: list[dict]) -> set[tuple[str, str]]:
    """The (category, relation) pairs the train split trains on."""
    return {(it["category"], it["relation"]) for it in train_items}


def _violates(hop: tuple, trained: set, train_bridges: set) -> bool:
    _, category, relation, bridge = hop
    return (category, relation) in trained and bridge in train_bridges


def check_unseen_bridges(hops, trained: set, train_bridges: set) -> None:
    """Raise if a hop (item name, category, relation, bridge) on a trained relation goes through a train bridge."""
    bad = [hop for hop in hops if _violates(hop, trained, train_bridges)]
    if bad:
        raise ValueError(f"hops on a trained relation through a train bridge: {bad}")


def item_hops(items: list[dict]) -> list[tuple]:
    """One hop per two-hop item: its bridge -> answer."""
    return [(it["name"], it["category"], it["relation"], it["bridge"]) for it in items]


def jbypass_items() -> list[dict]:
    """jbypass_two_hop.json's items, built as build_jbypass_dataset.main builds them."""
    items = build_items()
    validate(items)
    return add_swaps(items)


def build_all(base_items: list[dict], splits: dict) -> dict[Path, list[dict]]:
    """{output path: validated items} for the three sets; every hop of each passes check_unseen_bridges."""
    train = [it for it in base_items if it["name"] in set(splits["train"])]
    trained, train_bridges = trained_relations(train), {it["bridge"] for it in train}
    chains = three_hop_chains(trained, train_bridges)
    sets = {THREE_HOP_OUT: build_three_hop(chains),
            OOD_OUT: build_out_of_domain(),
            PARAPHRASE_OUT: build_paraphrases(base_items, splits)}
    hops = [hop for c in chains for hop in chain_hops(c)] + item_hops(sets[OOD_OUT] + sets[PARAPHRASE_OUT])
    check_unseen_bridges(hops, trained, train_bridges)
    for items in sets.values():
        validate_generalization(items, {it["prompt"] for it in train})
    return sets


def main():
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    for path, items in build_all(jbypass_items(), splits).items():
        path.write_text(json.dumps({"items": items}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {len(items)} items, {len({i['bridge'] for i in items})} bridges to {path}")


if __name__ == "__main__":
    main()
