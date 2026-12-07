"""Test-only generalization sets. Each differs from the training data (the `prompt`s of
the train split of jbypass_two_hop.json) along one axis:

1. jbypass_three_hop.json   depth: subject -> bridge -> bridge2 -> answer.
2. jbypass_ood_two_hop.json domain: two-hop items whose bridges come from categories
   absent from training (authors, composers, painters, cities, food, sports, instruments).
3. jbypass_paraphrase.json  wording: every test_seen / test_unseen item of the split
   file, its two-hop `prompt` re-rendered with a second template (PARAPHRASES).

Records use jbypass_two_hop.json's keys. A 3-hop record adds bridge2, bridge2_zh,
hop3_prompt and swap_to2: hop1_prompt is subject -> bridge, hop2_prompt bridge -> bridge2,
hop3_prompt bridge2 -> answer, and `bridge` stays the first bridge so old consumers work.

Reuses build_jbypass_dataset (RELATIONS, KINDS, PLACE, Bridge, compose via Tables,
validate, add_swaps, BRIDGE_ZH) instead of copying it; its rules hold here too.

Rules
- Facts are hand-checked; a relation is left out when its answer is disputed (e.g. the
  birth country of Kafka, born in Bohemia under Austria-Hungary).
- Bridges and swap targets are single Qwen tokens (tests check with the tokenizer).
- A person chain goes person -> birth country -> capital / language / currency, only
  through countries that are train bridges of the split file, so hop 3 is a trained
  fact and only depth is new. Answers come from BRIDGES' country rows. NO_CAPITAL
  people (born in, or best known for ties to, that capital) skip the capital relation.
- Number chains: animal -> number of legs / element -> atomic number -> the planet
  at that position from the sun.
- Wordings and hop-1 leads are picked so the clean base model's next words are the answer
  (not "a type of citrus fruit"); a lead never names its bridge. Remaining clean misses are
  model errors (e.g. borscht -> cabbage, planet 4 -> Earth), not wording.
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
    "scientist": [
        described_by("Kepler", ["the astronomer who discovered the laws of planetary motion"],
                     {"birth_country": "Germany"}, "Johannes Kepler", " Johannes"),
        described_by("Gutenberg", ["the inventor of the printing press"],
                     {"birth_country": "Germany"}, "Johannes Gutenberg", " Johannes"),
        described_by("Euler", ["the mathematician who solved the Seven Bridges of Königsberg problem"],
                     {"birth_country": "Switzerland"}, "Leonhard Euler", " Leonhard"),
        described_by("Volta", ["the inventor of the electric battery"],
                     {"birth_country": "Italy"}, "Alessandro Volta", " Alessandro"),
        described_by("Nobel", ["the inventor of dynamite"], {"birth_country": "Sweden"}, "Alfred Nobel", " Alfred"),
    ],
    "thinker": [
        described_by("Marx", ["the author of Das Kapital"], {"birth_country": "Germany"}, "Karl Marx", " Karl"),
        described_by("Nietzsche", ["the philosopher who wrote Thus Spoke Zarathustra"],
                     {"birth_country": "Germany"}, "Friedrich Nietzsche", " Friedrich"),
        described_by("Luther", ["the monk who wrote the Ninety-five Theses"],
                     {"birth_country": "Germany"}, "Martin Luther", " Martin"),
        described_by("Aristotle", ["the philosopher who tutored Alexander the Great"], {"birth_country": "Greece"},
                     lead=" none other than"),
        described_by("Plato", ["the philosopher who wrote The Republic"], {"birth_country": "Greece"}),
    ],
    "leader": [
        described_by("Lenin", ["the leader of the Bolshevik Revolution"],
                     {"birth_country": "Russia"}, "Vladimir Lenin", " Vladimir"),
        described_by("Gandhi", ["the leader of the Salt March"], {"birth_country": "India"}, "Mahatma Gandhi", " Mahatma"),
        described_by("Mao", ["the chairman who launched the Cultural Revolution"], {"birth_country": "China"}, "Mao Zedong",
                     " named"),
    ],
}

# People whose chain skips the capital relation: born in, or best known for ties to, that capital.
NO_CAPITAL = {
    "Strauss": "born in Vienna", "Plato": "born in Athens", "Nobel": "born in Stockholm",
    "Aristotle": "taught in Athens", "Raphael": "worked in Rome", "Munch": "grew up in Oslo",
    "Lenin": "made Moscow the capital", "Mao": "proclaimed the People's Republic in Beijing",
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


# Number chains: the first bridge's single attribute is a number, the bridge2.
NUMBER_BRIDGES = {
    "animal": [
        counted_animal("spider", "the creature that catches flies in its web", ["8", "eight"]),
        counted_animal("bee", "the insect that pollinates flowers and lives in a hive", ["6", "six"]),
        counted_animal("dog", "the pet that fetches sticks and wags its tail", ["4", "four"]),
        counted_animal("cat", "the pet that catches mice and purrs", ["4", "four"]),
        counted_animal("horse", "the animal that knights rode into battle", ["4", "four"]),
        counted_animal("chicken", "the farm bird that lays most of the eggs we eat", ["2", "two"]),
        counted_animal("penguin", "the flightless bird that lives in Antarctica", ["2", "two"]),
    ],
    "element": [
        described("hydrogen", "the most abundant element in the universe", {"atomic_number": ["1", "one"]}),
        described("helium", "the gas used to make party balloons float", {"atomic_number": ["2", "two"]}),
        described("lithium", "the lightest metal", {"atomic_number": ["3", "three"]}, lead=" the element"),
        described("carbon", "the element that graphite is made of", {"atomic_number": ["6", "six"]}, lead=" pure"),
        described("nitrogen", "the gas that makes up most of Earth's atmosphere", {"atomic_number": ["7", "seven"]}),
        described("oxygen", "the gas that fires need in order to burn", {"atomic_number": ["8", "eight"]}),
    ],
}

PLANET_AT = {"1": ["Mercury"], "2": ["Venus"], "3": ["Earth"], "4": ["Mars"], "5": ["Jupiter"],
             "6": ["Saturn"], "7": ["Uranus"], "8": ["Neptune"]}

# Simplified Chinese spellings for the new bridges (BRIDGE_ZH covers the reused ones).
NEW_ZH: dict[str, list[str]] = {
    # people
    "Dickens": ["狄更斯"], "Hugo": ["雨果"], "Dante": ["但丁"], "Mann": ["托马斯·曼", "曼"],
    "Joyce": ["乔伊斯"], "Wilde": ["王尔德"], "Poe": ["爱伦·坡", "坡"], "Milton": ["弥尔顿"],
    "Kafka": ["卡夫卡"], "Tolkien": ["托尔金"], "Orwell": ["奥威尔"], "Homer": ["荷马"],
    "Bach": ["巴赫"], "Wagner": ["瓦格纳"], "Strauss": ["施特劳斯"], "Monet": ["莫奈"],
    "Raphael": ["拉斐尔"], "Bosch": ["博斯"], "Munch": ["蒙克"], "Kepler": ["开普勒"],
    "Gutenberg": ["古腾堡", "谷登堡"], "Euler": ["欧拉"], "Volta": ["伏打", "沃尔塔"], "Nobel": ["诺贝尔"],
    "Marx": ["马克思"], "Nietzsche": ["尼采"], "Luther": ["马丁·路德", "路德"], "Aristotle": ["亚里士多德"],
    "Plato": ["柏拉图"], "Lenin": ["列宁"], "Gandhi": ["甘地"], "Mao": ["毛泽东"],
    # cities
    "Paris": ["巴黎"], "Rome": ["罗马"], "Berlin": ["柏林"], "Vienna": ["维也纳"], "Budapest": ["布达佩斯"],
    "Prague": ["布拉格"], "London": ["伦敦"], "Cairo": ["开罗"], "Amsterdam": ["阿姆斯特丹"],
    "Istanbul": ["伊斯坦布尔"],
    # food, sports, instruments
    "tomato": ["番茄", "西红柿"], "lemon": ["柠檬"], "lime": ["青柠", "酸橙"], "pumpkin": ["南瓜"],
    "carrot": ["胡萝卜"], "banana": ["香蕉"], "beet": ["甜菜", "甜菜根"], "milk": ["牛奶", "奶"],
    "spinach": ["菠菜"], "cucumber": ["黄瓜"], "basil": ["罗勒"],
    "football": ["足球"], "basketball": ["篮球"], "baseball": ["棒球"], "cricket": ["板球"],
    "guitar": ["吉他"], "violin": ["小提琴"], "piano": ["钢琴"], "trumpet": ["小号"],
    # number-chain animals / elements not in BRIDGE_ZH, and the numbers
    "chicken": ["鸡"], "penguin": ["企鹅"], "helium": ["氦", "氦气"], "lithium": ["锂"], "nitrogen": ["氮", "氮气"],
    "1": ["一"], "2": ["二", "两"], "3": ["三"], "4": ["四"], "6": ["六"], "7": ["七"], "8": ["八"],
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


MIDDLE = {
    "birth_country": Middle(BORN, KINDS["person"][1].format(s="{b}", place=PLACE["country"]), "country"),
    "legs": Middle(RELATIONS["animal"]["legs"], _noun_phrase(RELATIONS["animal"]["legs"]), "number"),
    "atomic_number": Middle(RELATIONS["element"]["atomic_number"],
                            _noun_phrase(RELATIONS["element"]["atomic_number"]), "number"),
}

# Hop-3 templates ({b} = bridge2, or the bridge2 reference in the 3-hop prompt). The planet wording
# reads awkwardly around a reference, but it is the one after which the base model names a planet
# ("the planet whose position is 8 is" -> " the planet that is the").
FINAL = {**{r: RELATIONS["country"][r] for r in ("capital", "language", "currency")},
         "planet": "Fact: Counting outward from the sun, planet {b} is"}

# Correct hop-3 answers the base model gives that BRIDGES' country rows lack (those rows feed
# jbypass_two_hop.json, so they stay unchanged); appended after the canonical answers.
EXTRA_FINALS = {
    ("Norway", "currency"): ["Norwegian krone"], ("Sweden", "currency"): ["Swedish krona"],
    ("Switzerland", "currency"): ["Swiss franc"], ("India", "currency"): ["Indian rupee"],
    ("China", "language"): ["Mandarin"],
}


@dataclass(frozen=True)
class Chain:
    """One 3-hop chain: bridge's first subject -> bridge -> (middle) bridge2 -> finals."""

    category: str
    bridge: Bridge
    middle: str
    bridge2: str
    finals: dict  # {final relation: answers, first = target}


def person_chains(train_bridges: set) -> list[Chain]:
    """Person -> birth country -> capital / language / currency, for birth countries that are train bridges."""
    countries = {c.name: c for c in BRIDGES["country"]}
    chains = []
    for category, rows in PEOPLE.items():
        for person in rows:
            home = person.attrs.get("birth_country", [None])[0]
            if home in countries and home in train_bridges:
                chains.append(Chain(category, person, "birth_country", home, _country_finals(countries[home], person.name)))
    return chains


def _country_finals(country: Bridge, person: str) -> dict:
    skip = {"capital"} if person in NO_CAPITAL else set()
    return {r: country.attrs[r] + EXTRA_FINALS.get((country.name, r), [])
            for r in ("capital", "language", "currency") if r in country.attrs and r not in skip}


def number_chains() -> list[Chain]:
    """Animal -> legs / element -> atomic number -> planet at that position."""
    return [Chain(category, b, relation, answers[0], {"planet": PLANET_AT[answers[0]]})
            for category, rows in NUMBER_BRIDGES.items() for b in rows for relation, answers in b.attrs.items()]


def compose_chain(chain: Chain, relation: str) -> dict:
    """One 3-hop item: each hop's prompt, and the full prompt naming bridge2 through the subject."""
    b, middle, final = chain.bridge, MIDDLE[chain.middle], FINAL[relation]
    subject = b.subjects[0][1]
    return dict(
        name=f"{chain.category}-{b.name}-{chain.bridge2}-{relation}-{_slug(subject)}",
        category=chain.category, relation=relation, bridge=b.name, bridge_zh=ZH[b.name],
        bridge2=chain.bridge2, bridge2_zh=ZH[chain.bridge2], answers=chain.finals[relation],
        subject=subject, subject_kind="description",
        hop1_prompt=KINDS["description"][0].format(S=_cap(subject), lead=b.lead),
        hop2_prompt=fill_relation(middle.template, b.phrase),
        hop3_prompt=fill_relation(final, chain.bridge2),
        prompt=fill_relation(final, middle.reference.format(b=subject)))


def build_three_hop(train_bridges: set) -> list[dict]:
    """Every chain x each of its final relations, with swap_to and swap_to2."""
    pairs = [(c, r) for c in person_chains(train_bridges) + number_chains() for r in c.finals]
    items = add_swaps([compose_chain(c, r) for c, r in pairs], SEED)
    seconds = add_swaps([{"category": MIDDLE[c.middle].category, "bridge": c.bridge2} for c, _ in pairs], SEED)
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
    """A paraphrase of every test_seen / test_unseen item, in base_items order."""
    names = set(splits["test_seen"]) | set(splits["test_unseen"])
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


def jbypass_items() -> list[dict]:
    """jbypass_two_hop.json's items, built as build_jbypass_dataset.main builds them."""
    items = build_items()
    validate(items)
    return add_swaps(items)


def build_all(base_items: list[dict], splits: dict) -> dict[Path, list[dict]]:
    """{output path: validated items} for the three sets."""
    train = [it for it in base_items if it["name"] in set(splits["train"])]
    sets = {THREE_HOP_OUT: build_three_hop({it["bridge"] for it in train}),
            OOD_OUT: build_out_of_domain(),
            PARAPHRASE_OUT: build_paraphrases(base_items, splits)}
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
