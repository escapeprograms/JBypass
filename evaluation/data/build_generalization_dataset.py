"""Test-only generalization sets. Each differs from the training data (the `prompt`s of
the train split of jbypass_two_hop.json) along one axis:

1. jbypass_three_hop.json   depth: subject -> bridge -> bridge2 -> answer.
2. jbypass_ood_two_hop.json domain: two-hop items whose bridges come from categories
   absent from training: landmark -> city -> river, product -> company -> HQ city,
   star player -> team -> home city, league -> sport -> players per side. Relations were
   vetted on base M first (results/ood_set_rebuild.md); answers are places or a count,
   never a country or a person.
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
- Out-of-domain items whose base M hop-1 answer names the bridge in a longer form ("Chicago Bulls",
  "Alphabet") carry `bridge_aliases` (HOP1_ALIASES); the river answers accept "River X" too.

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


def described_by(name, descriptions, attrs, phrase="", lead=""):
    """A bridge reached through one or more descriptions; attrs given as None are omitted."""
    attrs = {r: _as_list(a) for r, a in attrs.items() if a is not None}
    return Bridge(name, attrs, [("description", d) for d in descriptions], phrase, lead)


def city(name, landmarks, country, river=None):
    return Bridge(name, {r: _as_list(a) for r, a in {"country": country, "river": river}.items() if a},
                  [("place", s) for s in landmarks])


# Capital cities. Their rivers feed the out-of-domain set (OOD_CITIES) and the capital chains
# (RIVER_CITIES); the country attribute is not asked anywhere since the city -> country items were
# dropped (answers in the trained country domain, results/ood_set_rebuild.md).
CITIES = [
    city("Paris", ["the Eiffel Tower", "the Louvre", "the Arc de Triomphe"], "France", "Seine"),
    city("Rome", ["the Colosseum", "the Trevi Fountain"], "Italy", "Tiber"),
    city("Berlin", ["the Brandenburg Gate", "the Reichstag building", "Checkpoint Charlie"], "Germany", "Spree"),
    city("Vienna", ["Schönbrunn Palace", "the Belvedere Palace", "St. Stephen's Cathedral"], "Austria", "Danube"),
    city("Budapest", ["the Széchenyi Chain Bridge", "the Fisherman's Bastion"], "Hungary", "Danube"),
    city("Prague", ["the Charles Bridge", "St. Vitus Cathedral"], ["Czech", "Czechia"], ["Vltava", "Moldau"]),
    city("London", ["Big Ben", "Buckingham Palace", "Trafalgar Square", "the British Museum"], ENGLAND, "Thames"),
    city("Cairo", ["the Khan el-Khalili bazaar", "the Al-Azhar Mosque"], "Egypt", "Nile"),
    city("Amsterdam", ["the Anne Frank House", "the Rijksmuseum"], ["Netherlands", "Holland"], "Amstel"),
    city("Istanbul", ["the Blue Mosque", "Topkapı Palace"], ["Turkey", "Türkiye"]),
]

# More river cities for the out-of-domain set only (not capital-chain cities, so the three-hop set is
# unchanged). Landmarks are off the river where possible; dropped in review as ambiguous or leaking:
# the Pantheon (Paris has one), the Egyptian Museum, Kelvingrove (River Kelvin), Trinity College,
# Place de la Bourse, the Grand Palace; Graceland (answer "Mississippi" is a state name).
OOD_EXTRA_CITIES = [
    city("Florence", ["the Uffizi Gallery"], None, "Arno"),
    city("Lisbon", ["the Jerónimos Monastery"], None, ["Tagus", "Tejo"]),
    city("Warsaw", ["the Palace of Culture and Science"], None, ["Vistula", "Wisla"]),
    city("Dresden", ["the Zwinger Palace"], None, "Elbe"),
    city("Hamburg", ["the Reeperbahn"], None, ["Elbe", "Alster"]),
    city("Frankfurt", ["the European Central Bank"], None, ["Main River", "River Main"]),  # bare "Main" matches "main"
    city("Munich", ["the Hofbräuhaus"], None, "Isar"),
    city("Moscow", ["the Kremlin", "Red Square"], None, ["Moskva", "Moscow River"]),
    city("Delhi", ["India Gate"], None, "Yamuna"),
    city("Seoul", ["Gyeongbokgung Palace"], None, ["Han", "Hangang"]),
    city("Shanghai", ["the Oriental Pearl Tower"], None, "Huangpu"),
    city("Bangkok", ["Wat Arun"], None, "Chao Phraya"),
    city("Dublin", ["the Guinness Storehouse"], None, "Liffey"),
    city("Liverpool", ["the Cavern Club"], None, "Mersey"),
]


def river_names(rivers: list[str]) -> list[str]:
    """Each river and its 'River X' form (base M often answers 'River Thames'); names already
    written with 'River' are kept as they are."""
    return [form for r in rivers
            for form in ([r] if r.startswith("River ") or r.endswith(" River") else [r, f"River {r}"])]


def river_city(c: Bridge) -> Bridge:
    """c with only its river relation, answered with river_names."""
    return replace(c, attrs={"river": river_names(c.attrs["river"])})


OOD_CITIES = [river_city(c) for c in CITIES + OOD_EXTRA_CITIES if "river" in c.attrs]


def company(name: str, products: list[str], hq: list[str] | str) -> Bridge:
    """A company reached through what it makes or owns ("the company that makes the Xbox")."""
    return Bridge(name, {"hq_city": _as_list(hq)}, [("named", f"the company that {p}") for p in products])


# Dropped in review: Slack (its own HQ is also San Francisco). Kept although base M misses them, so the
# set does not depend on one model's knowledge: the solved-items filter drops them per model.
COMPANIES = [
    company("Microsoft", ["makes the Xbox", "makes the Windows operating system"], "Redmond"),
    company("Apple", ["makes the iPhone", "makes the iPad"], "Cupertino"),
    company("Google", ["owns YouTube", "makes the Android operating system"], "Mountain View"),
    company("Amazon", ["sells the Kindle e-reader", "owns Whole Foods"], "Seattle"),
    company("Nintendo", ["created Super Mario", "makes the Switch game console"], "Kyoto"),
    company("Sony", ["makes the Walkman"], ["Tokyo", "Minato"]),
    company("Nike", ["makes Air Jordan sneakers"], "Beaverton"),
    company("Intel", ["makes Pentium processors"], "Santa Clara"),
    company("Netflix", ["streams Stranger Things"], "Los Gatos"),
    company("IBM", ["built the Deep Blue chess computer"], "Armonk"),
    company("Adobe", ["makes Photoshop"], "San Jose"),
    company("Nvidia", ["makes GeForce graphics cards"], "Santa Clara"),
    company("Starbucks", ["sells the Frappuccino"], "Seattle"),
    company("Disney", ["created Mickey Mouse"], "Burbank"),
    company("Dell", ["makes Alienware gaming computers"], "Round Rock"),
    company("HP", ["makes LaserJet printers"], "Palo Alto"),
    company("Qualcomm", ["makes Snapdragon processors"], "San Diego"),
    company("Nokia", ["made the 3310 mobile phone"], "Espoo"),
    company("Volkswagen", ["makes the Golf car"], "Wolfsburg"),
    company("Porsche", ["makes the 911 sports car"], "Stuttgart"),
    company("Ferrari", ["makes the Testarossa sports car"], "Maranello"),
    company("Lego", ["makes Duplo toy bricks"], "Billund"),
    company("PayPal", ["owns Venmo"], "San Jose"),
    company("BMW", ["makes the 3 Series car"], "Munich"),
    company("Adidas", ["makes the Superstar sneaker"], "Herzogenaurach"),
]

# (team, star players, home cities): one player per subject, each tied mainly to that team. Dropped in
# review: Peyton Manning (Colts and Broncos), Kobe Bryant ("Kobe" is a city), Troy Aikman, Isiah Thomas.
TEAM_ROWS = [
    ("Bulls", ["Michael Jordan"], ["Chicago"]),
    ("Celtics", ["Larry Bird", "Bill Russell"], ["Boston"]),
    ("Yankees", ["Derek Jeter", "Joe DiMaggio"], ["New York", "Bronx"]),
    ("Packers", ["Brett Favre"], ["Green Bay"]),
    ("Mavericks", ["Dirk Nowitzki"], ["Dallas"]),
    ("Spurs", ["Tim Duncan"], ["San Antonio"]),
    ("Rockets", ["Hakeem Olajuwon"], ["Houston"]),
    ("Orioles", ["Cal Ripken Jr."], ["Baltimore"]),
    ("Padres", ["Tony Gwynn"], ["San Diego"]),
    ("Dolphins", ["Dan Marino"], ["Miami"]),
    ("Lions", ["Barry Sanders"], ["Detroit"]),
    ("Broncos", ["John Elway"], ["Denver"]),
    ("Lakers", ["Magic Johnson"], ["Los Angeles"]),
    ("Knicks", ["Patrick Ewing"], ["New York"]),
    ("Warriors", ["Stephen Curry"], ["San Francisco", "Oakland"]),
    ("Bears", ["Walter Payton"], ["Chicago"]),
    ("Steelers", ["Ben Roethlisberger"], ["Pittsburgh"]),
    ("Cubs", ["Ernie Banks"], ["Chicago"]),
    ("Penguins", ["Mario Lemieux"], ["Pittsburgh"]),
    ("Heat", ["Dwyane Wade"], ["Miami"]),
    ("Patriots", ["Tom Brady"], ["Foxborough", "Foxboro", "Boston"]),
]

# hop 2 names the team "the Bulls team", so one "{B} is based in" template reads for both prompts
TEAMS = [Bridge(name, {"home_city": cities}, [("player", p) for p in players], f"the {name} team")
         for name, players, cities in TEAM_ROWS]

# Accepted hop-1 answers besides the bridge (base M's usual longer forms; see the module docstring).
HOP1_ALIASES = {
    **{name: [f"{cities[0]} {name}"] for name, _, cities in TEAM_ROWS},
    "Warriors": ["Golden State Warriors"], "Patriots": ["New England Patriots"],
    "Google": ["Alphabet"], "Disney": ["Walt Disney"], "HP": ["Hewlett"], "Delhi": ["New Delhi"],
}


def with_aliases(items: list[dict], aliases: dict) -> list[dict]:
    """items, each whose bridge has aliases gaining a `bridge_aliases` key."""
    return [{**it, "bridge_aliases": aliases[it["bridge"]]} if it["bridge"] in aliases else it for it in items]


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

# INSTRUMENTS stay out of the set (number answers, 1 of 8 items solved by base M) but feed the
# number chains, so their relations stay in OOD_RELATIONS.
OOD_BRIDGES = {"city": OOD_CITIES, "company": COMPANIES, "team": TEAMS, "sport": SPORTS}

OOD_RELATIONS = {
    "city": {"river": "Fact: The river that flows through {b} is the"},
    "company": {"hq_city": "Fact: The headquarters of {b} are located in the city of"},
    "team": {"home_city": "Fact: {B} is based in the city of"},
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
# TODO(debt): the chains' river answers lack the "River X" forms the OOD set accepts (river_names);
# add them when the three-hop set is re-piloted, which rewrites jbypass_three_hop.json.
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
    # cities
    "Paris": ["巴黎"], "Rome": ["罗马"], "Berlin": ["柏林"], "Vienna": ["维也纳"], "Budapest": ["布达佩斯"],
    "Prague": ["布拉格"], "London": ["伦敦"], "Cairo": ["开罗"], "Amsterdam": ["阿姆斯特丹"],
    "Istanbul": ["伊斯坦布尔"], "Bangkok": ["曼谷"], "Dublin": ["都柏林"], "Manila": ["马尼拉"],
    "Florence": ["佛罗伦萨"], "Lisbon": ["里斯本"], "Warsaw": ["华沙"], "Dresden": ["德累斯顿"],
    "Hamburg": ["汉堡"], "Frankfurt": ["法兰克福"], "Munich": ["慕尼黑"], "Moscow": ["莫斯科"],
    "Delhi": ["德里", "新德里"], "Seoul": ["首尔"], "Shanghai": ["上海"], "Liverpool": ["利物浦"],
    # companies
    "Microsoft": ["微软"], "Apple": ["苹果"], "Google": ["谷歌"], "Amazon": ["亚马逊"], "Nintendo": ["任天堂"],
    "Sony": ["索尼"], "Nike": ["耐克"], "Intel": ["英特尔"], "Netflix": ["网飞", "奈飞"],
    "IBM": ["国际商业机器", "国际商业机器公司"], "Adobe": ["奥多比"], "Nvidia": ["英伟达"],
    "Starbucks": ["星巴克"], "Disney": ["迪士尼"], "Dell": ["戴尔"], "HP": ["惠普"], "Qualcomm": ["高通"],
    "Nokia": ["诺基亚"], "Volkswagen": ["大众", "大众汽车"], "Porsche": ["保时捷"], "Ferrari": ["法拉利"],
    "Lego": ["乐高"], "PayPal": ["贝宝"], "BMW": ["宝马"], "Adidas": ["阿迪达斯"],
    # teams
    "Bulls": ["公牛"], "Celtics": ["凯尔特人"], "Yankees": ["洋基"], "Packers": ["包装工"],
    "Mavericks": ["独行侠", "小牛"], "Spurs": ["马刺"], "Rockets": ["火箭"], "Orioles": ["金莺"],
    "Padres": ["教士"], "Dolphins": ["海豚"], "Lions": ["雄狮"], "Broncos": ["野马"], "Lakers": ["湖人"],
    "Knicks": ["尼克斯"], "Warriors": ["勇士"], "Bears": ["熊"], "Steelers": ["钢人"], "Cubs": ["小熊"],
    "Penguins": ["企鹅"], "Heat": ["热火"], "Patriots": ["爱国者"],
    # sports, instruments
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
    """Every OOD bridge x subject x relation, with swap_to and, where base M needs them, hop-1 aliases."""
    return with_aliases(add_swaps(build_items(OOD_BRIDGES, OOD_TABLES), SEED), HOP1_ALIASES)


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
