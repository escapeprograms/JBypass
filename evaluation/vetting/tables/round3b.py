"""Round 3b: founder -> company -> HQ city with a fixed hop-1 template and the reviewer's fixes.
`ood_set_rebuild.md` §2d (listed under round 3)."""

from evaluation.vetting.relation import Relation

FOUNDER_HQ = Relation(
    "founder_hq",
    "Fact: The headquarters of the company founded by {s} are located in the city of",
    "Fact: The name of the company founded by {s} is",
    "Fact: The headquarters of {p} are located in the city of",
    "Fact: The headquarters of {E} are located in the city of",
    "Fact: The headquarters of the company are located in the city of",
    tuple((s, s, b, a, [b] + al, b) for s, b, a, al in [
        ("Bill Gates", "Microsoft", ["Redmond"], []),
        ("Steve Jobs", "Apple", ["Cupertino"], []),
        ("Larry Page", "Google", ["Mountain View"], ["Alphabet"]),
        ("Jeff Bezos", "Amazon", ["Seattle"], []),
        ("Mark Zuckerberg", "Facebook", ["Menlo Park"], ["Meta"]),
        ("Gordon Moore", "Intel", ["Santa Clara"], []),
        ("Phil Knight", "Nike", ["Beaverton"], []),
        ("Reed Hastings", "Netflix", ["Los Gatos"], []),
        ("Pierre Omidyar", "eBay", ["San Jose"], []),
        ("Jensen Huang", "Nvidia", ["Santa Clara"], []),
        ("John Warnock", "Adobe", ["San Jose"], []),
        ("Jim Sinegal", "Costco", ["Issaquah"], []),
        ("Brian Chesky", "Airbnb", ["San Francisco"], []),
        ("Travis Kalanick", "Uber", ["San Francisco"], []),
    ]))

RELATIONS = (FOUNDER_HQ,)
