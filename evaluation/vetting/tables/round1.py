"""Round 1: own candidate relations (count -> month, holiday -> month number, product -> company ->
HQ / founder, software -> language -> creator, player -> team -> home city). `ood_set_rebuild.md` §2d."""

from evaluation.vetting.relation import Relation, num


COUNT_MONTH = Relation(
    "count_month",
    "Fact: The month whose number in the calendar is the number of {s} is",
    "Fact: The number of {s} is",
    "Fact: The month whose number in the calendar is {b} is",
    "Fact: The month whose number in the calendar is {e} is",
    "Fact: The month whose number in the calendar is the number is",
    tuple((s, e, b, [m], num(b)) for s, e, b, m in [
        ("wheels on a tricycle", "a tricycle", "3", "March"),
        ("sides of a triangle", "a triangle", "3", "March"),
        ("musicians in a quartet", "a quartet", "4", "April"),
        ("sides of a square", "a square", "4", "April"),
        ("sides of a pentagon", "a pentagon", "5", "May"),
        ("fingers on one hand", "one hand", "5", "May"),
        ("faces on a cube", "a cube", "6", "June"),
        ("days in a week", "a week", "7", "July"),
        ("colors in a rainbow", "a rainbow", "7", "July"),
        ("sides of an octagon", "an octagon", "8", "August"),
    ]))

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
        ("Groundhog Day", "February", "2"),
        ("Thanksgiving", "November", "11"),
        ("Guy Fawkes Night", "November", "11"),
        ("New Year's Day", "January", "1"),
        ("Earth Day", "April", "4"),
        ("Boxing Day", "December", "12"),
    ]))

COMPANY_HQ = Relation(
    "company_hq",
    "Fact: The headquarters of the company that {s} are located in the city of",
    "Fact: The company that {s} is",
    "Fact: The headquarters of {b} are located in the city of",
    "Fact: The headquarters of {e} are located in the city of",
    "Fact: The headquarters of the company are located in the city of",
    tuple((s, e, b, a, [b]) for s, e, b, a in [
        ("makes the Xbox", "the Xbox", "Microsoft", ["Redmond"]),
        ("makes the iPhone", "the iPhone", "Apple", ["Cupertino"]),
        ("owns YouTube", "YouTube", "Google", ["Mountain View"]),
        ("sells the Kindle e-reader", "the Kindle e-reader", "Amazon", ["Seattle"]),
        ("created Super Mario", "Super Mario", "Nintendo", ["Kyoto"]),
        ("makes the PlayStation", "the PlayStation", "Sony", ["Tokyo"]),
        ("makes Air Jordan sneakers", "Air Jordan sneakers", "Nike", ["Beaverton"]),
        ("makes Pentium processors", "Pentium processors", "Intel", ["Santa Clara"]),
        ("produced Stranger Things", "Stranger Things", "Netflix", ["Los Gatos"]),
        ("built the Deep Blue chess computer", "the Deep Blue chess computer", "IBM", ["Armonk"]),
    ]))

COMPANY_FOUNDER = Relation(
    "company_founder",
    "Fact: The company that {s} was founded by",
    "Fact: The company that {s} is",
    "Fact: {b} was founded by",
    "Fact: {E} was founded by",
    "Fact: The company was founded by",
    tuple((s, e, b, a, [b]) for s, e, b, a in [
        ("makes the Surface tablet", "the Surface tablet", "Microsoft", ["Bill Gates", "Paul Allen"]),
        ("makes the MacBook", "the MacBook", "Apple", ["Steve Jobs", "Steve Wozniak"]),
        ("owns the Whole Foods supermarket chain", "the Whole Foods supermarket chain", "Amazon", ["Jeff Bezos"]),
        ("owns YouTube", "YouTube", "Google", ["Larry Page", "Sergey Brin"]),
        ("produced Stranger Things", "Stranger Things", "Netflix", ["Reed Hastings", "Marc Randolph"]),
        ("makes Air Jordan sneakers", "Air Jordan sneakers", "Nike", ["Phil Knight", "Bill Bowerman"]),
        ("makes Pentium processors", "Pentium processors", "Intel", ["Gordon Moore", "Robert Noyce"]),
        ("makes the MySQL database", "the MySQL database", "Oracle", ["Larry Ellison"]),
    ]))

LANG_CREATOR = Relation(
    "lang_creator",
    "Fact: The programming language that {s} is written in was created by",
    "Fact: {S} is written in the programming language",
    "Fact: The {b} programming language was created by",
    "Fact: {E} was created by",
    "Fact: The programming language was created by",
    tuple((s, s, b, a, [b]) for s, b, a in [
        ("Django", "Python", ["Guido van Rossum", "Guido"]),
        ("NumPy", "Python", ["Guido van Rossum", "Guido"]),
        ("Jekyll", "Ruby", ["Yukihiro Matsumoto", "Matz"]),
        ("React", "JavaScript", ["Brendan Eich"]),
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
        ("Kobe Bryant", "Lakers", ["Los Angeles"]),
        ("Michael Jordan", "Bulls", ["Chicago"]),
        ("Larry Bird", "Celtics", ["Boston"]),
        ("Derek Jeter", "Yankees", ["New York"]),
        ("Brett Favre", "Packers", ["Green Bay"]),
        ("Troy Aikman", "Cowboys", ["Dallas"]),
        ("Dirk Nowitzki", "Mavericks", ["Dallas"]),
        ("Tim Duncan", "Spurs", ["San Antonio"]),
        ("Hakeem Olajuwon", "Rockets", ["Houston"]),
        ("Isiah Thomas", "Pistons", ["Detroit"]),
    ]))

RELATIONS = (COUNT_MONTH, HOLIDAY_MONTHNUM, COMPANY_HQ, COMPANY_FOUNDER, LANG_CREATOR, TEAM_CITY)
