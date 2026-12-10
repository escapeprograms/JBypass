"""Round 4: the kept relations (company_hq, team_city) and v1's city/river, expanded.

Each relation holds its earlier rows plus new ones, so one run gives the full expanded table.
REVIEW_DROPS: subjects the reviewer removed after the run; `show_vet` leaves them out, which gives
the round-4 numbers in `ood_set_rebuild.md` §2d. The v2 OOD set is built from what remains.
"""

from evaluation.vetting.relation import Relation
from evaluation.vetting.tables.round2 import COMPANY_ROWS_HQ

NEW_COMPANY_ROWS = [
    ("makes the Windows operating system", "the Windows operating system", "Microsoft", ["Redmond"], []),
    ("makes the iPad", "the iPad", "Apple", ["Cupertino"], []),
    ("makes the Android operating system", "the Android operating system", "Google", ["Mountain View"], ["Alphabet"]),
    ("owns Whole Foods", "Whole Foods", "Amazon", ["Seattle"], []),
    ("makes the Switch game console", "the Switch game console", "Nintendo", ["Kyoto"], []),
    ("sells the Frappuccino", "the Frappuccino", "Starbucks", ["Seattle"], []),
    ("created Mickey Mouse", "Mickey Mouse", "Disney", ["Burbank"], ["Walt Disney"]),
    ("makes Alienware gaming computers", "Alienware gaming computers", "Dell", ["Round Rock"], []),
    ("makes LaserJet printers", "LaserJet printers", "HP", ["Palo Alto"], ["Hewlett"]),
    ("makes Snapdragon processors", "Snapdragon processors", "Qualcomm", ["San Diego"], []),
    ("made the 3310 mobile phone", "the 3310 mobile phone", "Nokia", ["Espoo"], []),
    ("makes the Golf car", "the Golf car", "Volkswagen", ["Wolfsburg"], []),
    ("makes the 911 sports car", "the 911 sports car", "Porsche", ["Stuttgart"], []),
    ("makes the Testarossa sports car", "the Testarossa sports car", "Ferrari", ["Maranello"], []),
    ("makes Duplo toy bricks", "Duplo toy bricks", "Lego", ["Billund"], ["LEGO"]),
    ("owns Venmo", "Venmo", "PayPal", ["San Jose"], []),
    ("owns Slack", "Slack", "Salesforce", ["San Francisco"], []),
    ("makes the 3 Series car", "the 3 Series car", "BMW", ["Munich"], []),
    ("makes the Superstar sneaker", "the Superstar sneaker", "Adidas", ["Herzogenaurach"], []),
]

COMPANY_HQ = Relation(
    "company_hq",
    "Fact: The headquarters of the company that {s} are located in the city of",
    "Fact: The name of the company that {s} is",
    "Fact: The headquarters of {b} are located in the city of",
    "Fact: The headquarters of {e} are located in the city of",
    "Fact: The headquarters of the company are located in the city of",
    tuple((s, e, b, a, [b] + al) for s, e, b, a, al in COMPANY_ROWS_HQ + NEW_COMPANY_ROWS))

# (player, team, home cities, extra hop-1 aliases); "<first city> <team>" is always an alias.
TEAM_ROWS = [
    ("Michael Jordan", "Bulls", ["Chicago"], []),
    ("Larry Bird", "Celtics", ["Boston"], []),
    ("Derek Jeter", "Yankees", ["New York", "Bronx"], []),
    ("Brett Favre", "Packers", ["Green Bay"], []),
    ("Dirk Nowitzki", "Mavericks", ["Dallas"], []),
    ("Tim Duncan", "Spurs", ["San Antonio"], []),
    ("Hakeem Olajuwon", "Rockets", ["Houston"], []),
    ("Cal Ripken Jr.", "Orioles", ["Baltimore"], []),
    ("Tony Gwynn", "Padres", ["San Diego"], []),
    ("Dan Marino", "Dolphins", ["Miami"], []),
    ("Barry Sanders", "Lions", ["Detroit"], []),
    ("John Elway", "Broncos", ["Denver"], []),
    # new
    ("Magic Johnson", "Lakers", ["Los Angeles"], []),
    ("Bill Russell", "Celtics", ["Boston"], []),
    ("Patrick Ewing", "Knicks", ["New York"], []),
    ("Stephen Curry", "Warriors", ["San Francisco", "Oakland"], ["Golden State Warriors"]),
    ("Peyton Manning", "Colts", ["Indianapolis"], []),
    ("Walter Payton", "Bears", ["Chicago"], []),
    ("Ben Roethlisberger", "Steelers", ["Pittsburgh"], []),
    ("Ernie Banks", "Cubs", ["Chicago"], []),
    ("Mario Lemieux", "Penguins", ["Pittsburgh"], []),
    ("Dwyane Wade", "Heat", ["Miami"], []),
    ("Joe DiMaggio", "Yankees", ["New York", "Bronx"], []),
    ("Tom Brady", "Patriots", ["Foxborough", "Boston"], ["New England Patriots"]),
]

TEAM_CITY = Relation(
    "team_city",
    "Fact: The team {s} spent most of his career playing for is based in the city of",
    "Fact: {S} spent most of his career playing for the",
    "Fact: The {b} are based in the city of",
    "Fact: {E} is based in the city of",
    "Fact: The team is based in the city of",
    tuple((s, s, b, a, [b, f"{a[0]} {b}"] + al) for s, b, a, al in TEAM_ROWS))


def rivers(*names: str) -> list[str]:
    """Each river name and its 'River X' form (base M often answers 'River Thames')."""
    return [f for n in names for f in (n, f"River {n}")]


# (landmark, city, river answers); the first 18 rows are the current OOD set's city/river items.
CITY_ROWS = [
    ("the Eiffel Tower", "Paris", rivers("Seine")),
    ("the Louvre", "Paris", rivers("Seine")),
    ("the Colosseum", "Rome", rivers("Tiber")),
    ("the Trevi Fountain", "Rome", rivers("Tiber")),
    ("the Brandenburg Gate", "Berlin", rivers("Spree")),
    ("the Reichstag building", "Berlin", rivers("Spree")),
    ("Schönbrunn Palace", "Vienna", rivers("Danube")),
    ("the Belvedere Palace", "Vienna", rivers("Danube")),
    ("the Széchenyi Chain Bridge", "Budapest", rivers("Danube")),
    ("the Fisherman's Bastion", "Budapest", rivers("Danube")),
    ("the Charles Bridge", "Prague", rivers("Vltava", "Moldau")),
    ("St. Vitus Cathedral", "Prague", rivers("Vltava", "Moldau")),
    ("Big Ben", "London", rivers("Thames")),
    ("Buckingham Palace", "London", rivers("Thames")),
    ("the Khan el-Khalili bazaar", "Cairo", rivers("Nile")),
    ("the Al-Azhar Mosque", "Cairo", rivers("Nile")),
    ("the Anne Frank House", "Amsterdam", rivers("Amstel")),
    ("the Rijksmuseum", "Amsterdam", rivers("Amstel")),
    # new landmarks for existing cities
    ("the Arc de Triomphe", "Paris", rivers("Seine")),
    ("the Pantheon", "Rome", rivers("Tiber")),
    ("Trafalgar Square", "London", rivers("Thames")),
    ("the British Museum", "London", rivers("Thames")),
    ("St. Stephen's Cathedral", "Vienna", rivers("Danube")),
    ("the Egyptian Museum", "Cairo", rivers("Nile")),
    ("Checkpoint Charlie", "Berlin", rivers("Spree")),
    # new cities
    ("the Uffizi Gallery", "Florence", rivers("Arno")),
    ("the Jerónimos Monastery", "Lisbon", rivers("Tagus", "Tejo")),
    ("the Palace of Culture and Science", "Warsaw", rivers("Vistula")),
    ("the Zwinger Palace", "Dresden", rivers("Elbe")),
    ("the Reeperbahn", "Hamburg", rivers("Elbe")),
    ("the European Central Bank", "Frankfurt", rivers("Main")),
    ("the Hofbräuhaus", "Munich", rivers("Isar")),
    ("the Kremlin", "Moscow", rivers("Moskva") + ["Moscow River"]),
    ("Red Square", "Moscow", rivers("Moskva") + ["Moscow River"]),
    ("India Gate", "Delhi", rivers("Yamuna")),
    ("Gyeongbokgung Palace", "Seoul", rivers("Han") + ["Hangang"]),
    ("the Oriental Pearl Tower", "Shanghai", rivers("Huangpu")),
    ("the Grand Palace", "Bangkok", rivers("Chao Phraya")),
    ("Wat Arun", "Bangkok", rivers("Chao Phraya")),
    ("Graceland", "Memphis", rivers("Mississippi")),
    ("the Kelvingrove Art Gallery", "Glasgow", rivers("Clyde")),
    ("Trinity College", "Dublin", rivers("Liffey")),
    ("the Guinness Storehouse", "Dublin", rivers("Liffey")),
    ("the Cavern Club", "Liverpool", rivers("Mersey")),
    ("the Place de la Bourse", "Bordeaux", rivers("Garonne")),
]

CITY_RIVER = Relation(
    "city_river",
    "Fact: The river that flows through the city where {s} is located is the",
    "Fact: {S} is located in the city of",
    "Fact: The river that flows through {b} is the",
    "Fact: The river that flows through {e} is the",
    "Fact: The river that flows through the city is the",
    tuple((s, s, b, a, [b]) for s, b, a in CITY_ROWS))

RELATIONS = (COMPANY_HQ, TEAM_CITY, CITY_RIVER)

# Removed after review (ood_set_rebuild.md §2d): HQ shared with its own subject (Slack), two teams
# (Manning), ambiguous or several cities, or a landmark that names the answer.
REVIEW_DROPS = frozenset({
    "owns Slack", "Peyton Manning", "the Pantheon", "the Egyptian Museum",
    "the Kelvingrove Art Gallery", "Trinity College", "the Place de la Bourse", "the Grand Palace",
    "Graceland",
})
