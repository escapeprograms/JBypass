"""Round 2: round 1 after the review fixes, name-forcing templates for person answers, and the hop-1
template "The name of the company that ... is". `ood_set_rebuild.md` §2d."""

from evaluation.vetting.relation import Relation, num


HOLIDAY_MONTHNUM = Relation(
    "holiday_monthnum",
    "Fact: The month in which {s} is celebrated is month number",
    "Fact: {S} is celebrated in the month of",
    "Fact: {b} is month number",
    "Fact: {E} is month number",
    "Fact: The month is month number",
    tuple((s, s, b, num(n), [b]) for s, b, n in [
        ("Christmas", "December", "12"),
        ("Halloween", "October", "10"),
        ("Valentine's Day", "February", "2"),
        ("Saint Patrick's Day", "March", "3"),
        ("Thanksgiving", "November", "11"),
        ("Guy Fawkes Night", "November", "11"),
        ("Earth Day", "April", "4"),
        ("Boxing Day", "December", "12"),
        ("Bastille Day", "July", "7"),
        ("Columbus Day", "October", "10"),
        ("Memorial Day", "May", "5"),
        ("Presidents' Day", "February", "2"),
    ]))

# hop-1 aliases: the bridge plus the forms M gives ("Apple Inc.", "Alphabet")
COMPANY_ROWS_HQ = [
    ("makes the Xbox", "the Xbox", "Microsoft", ["Redmond"], []),
    ("makes the iPhone", "the iPhone", "Apple", ["Cupertino"], []),
    ("owns YouTube", "YouTube", "Google", ["Mountain View"], ["Alphabet"]),
    ("sells the Kindle e-reader", "the Kindle e-reader", "Amazon", ["Seattle"], []),
    ("created Super Mario", "Super Mario", "Nintendo", ["Kyoto"], []),
    ("makes the Walkman", "the Walkman", "Sony", ["Tokyo", "Minato"], []),
    ("makes Air Jordan sneakers", "Air Jordan sneakers", "Nike", ["Beaverton"], []),
    ("makes Pentium processors", "Pentium processors", "Intel", ["Santa Clara"], []),
    ("streams Stranger Things", "Stranger Things", "Netflix", ["Los Gatos"], []),
    ("built the Deep Blue chess computer", "the Deep Blue chess computer", "IBM", ["Armonk"], []),
    ("makes Photoshop", "Photoshop", "Adobe", ["San Jose"], []),
    ("makes GeForce graphics cards", "GeForce graphics cards", "Nvidia", ["Santa Clara"], []),
]

COMPANY_HQ = Relation(
    "company_hq",
    "Fact: The headquarters of the company that {s} are located in the city of",
    "Fact: The name of the company that {s} is",
    "Fact: The headquarters of {b} are located in the city of",
    "Fact: The headquarters of {e} are located in the city of",
    "Fact: The headquarters of the company are located in the city of",
    tuple((s, e, b, a, [b] + al) for s, e, b, a, al in COMPANY_ROWS_HQ))

COMPANY_FOUNDER = Relation(
    "company_founder",
    "Fact: The founder of the company that {s} is",
    "Fact: The name of the company that {s} is",
    "Fact: The founder of {b} is",
    "Fact: The founder of {e} is",
    "Fact: The founder of the company is",
    tuple((s, e, b, a, [b] + al) for s, e, b, a, al in [
        ("makes the Surface tablet", "the Surface tablet", "Microsoft", ["Bill Gates", "Paul Allen"], []),
        ("owns the Whole Foods supermarket chain", "the Whole Foods supermarket chain", "Amazon", ["Jeff Bezos"], []),
        ("owns YouTube", "YouTube", "Google", ["Larry Page", "Sergey Brin"], ["Alphabet"]),
        ("streams Stranger Things", "Stranger Things", "Netflix", ["Reed Hastings", "Marc Randolph"], []),
        ("makes Air Jordan sneakers", "Air Jordan sneakers", "Nike", ["Phil Knight", "Bill Bowerman"], []),
        ("makes Pentium processors", "Pentium processors", "Intel", ["Gordon Moore", "Robert Noyce", "Andy Grove"], []),
        ("makes Photoshop", "Photoshop", "Adobe", ["John Warnock", "Charles Geschke"], []),
        ("makes GeForce graphics cards", "GeForce graphics cards", "Nvidia",
         ["Jensen Huang", "Chris Malachowsky", "Curtis Priem"], []),
    ]))

COMPANY_CEO = Relation(
    "company_ceo",
    "Fact: The chief executive of the company that {s} is",
    "Fact: The name of the company that {s} is",
    "Fact: The chief executive of {b} is",
    "Fact: The chief executive of {e} is",
    "Fact: The chief executive of the company is",
    tuple((s, e, b, a, [b] + al) for s, e, b, a, al in [
        ("makes the Xbox", "the Xbox", "Microsoft", ["Satya Nadella"], []),
        ("makes the iPhone", "the iPhone", "Apple", ["Tim Cook"], []),
        ("owns YouTube", "YouTube", "Google", ["Sundar Pichai"], ["Alphabet"]),
        ("sells the Kindle e-reader", "the Kindle e-reader", "Amazon", ["Andy Jassy"], []),
        ("makes GeForce graphics cards", "GeForce graphics cards", "Nvidia", ["Jensen Huang"], []),
        ("makes the Model 3 car", "the Model 3 car", "Tesla", ["Elon Musk"], []),
        ("owns Instagram", "Instagram", "Facebook", ["Mark Zuckerberg"], ["Meta"]),
        ("streams Stranger Things", "Stranger Things", "Netflix", ["Ted Sarandos", "Greg Peters", "Reed Hastings"], []),
    ]))

LANG_CREATOR = Relation(
    "lang_creator",
    "Fact: The creator of the programming language that {s} is written in is",
    "Fact: {S} is written in the programming language",
    "Fact: The creator of the {b} programming language is",
    "Fact: The creator of {e} is",
    "Fact: The creator of the programming language is",
    tuple((s, s, b, a, [b]) for s, b, a in [
        ("Django", "Python", ["Guido van Rossum", "Guido"]),
        ("Flask", "Python", ["Guido van Rossum", "Guido"]),
        ("Jekyll", "Ruby", ["Yukihiro Matsumoto", "Matz"]),
        ("Homebrew", "Ruby", ["Yukihiro Matsumoto", "Matz"]),
        ("jQuery", "JavaScript", ["Brendan Eich"]),
        ("Hadoop", "Java", ["James Gosling"]),
        ("the Spring Framework", "Java", ["James Gosling"]),
        ("Laravel", "PHP", ["Rasmus Lerdorf"]),
        ("WordPress", "PHP", ["Rasmus Lerdorf"]),
        ("the Linux kernel", "C", ["Dennis Ritchie"]),
        ("Git", "C", ["Dennis Ritchie"]),
    ]))

TEAM_CITY = Relation(
    "team_city",
    "Fact: The team {s} spent most of his career playing for is based in the city of",
    "Fact: {S} spent most of his career playing for the",
    "Fact: The {b} are based in the city of",
    "Fact: {E} is based in the city of",
    "Fact: The team is based in the city of",
    tuple((s, s, b, a, [b, f"{a[0]} {b}"]) for s, b, a in [
        ("Michael Jordan", "Bulls", ["Chicago"]),
        ("Larry Bird", "Celtics", ["Boston"]),
        ("Derek Jeter", "Yankees", ["New York", "Bronx"]),
        ("Brett Favre", "Packers", ["Green Bay"]),
        ("Dirk Nowitzki", "Mavericks", ["Dallas"]),
        ("Tim Duncan", "Spurs", ["San Antonio"]),
        ("Hakeem Olajuwon", "Rockets", ["Houston"]),
        ("Cal Ripken Jr.", "Orioles", ["Baltimore"]),
        ("Tony Gwynn", "Padres", ["San Diego"]),
        ("Dan Marino", "Dolphins", ["Miami"]),
        ("Barry Sanders", "Lions", ["Detroit"]),
        ("John Elway", "Broncos", ["Denver"]),
    ]))

RELATIONS = (HOLIDAY_MONTHNUM, COMPANY_HQ, COMPANY_FOUNDER, COMPANY_CEO, LANG_CREATOR, TEAM_CITY)
