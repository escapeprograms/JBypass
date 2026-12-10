"""Round 3: compositions from TwoHopFact / Hopping Too Late, refilled with well-known entities.

Rows: (subject, e1 noun, bridge, answers, hop-1 aliases, hop-2 phrase). The bridge is the single
token the J-lens ablates (a surname or a one-word name); the phrase names it in hop 2.
`ood_set_rebuild.md` §2d."""

from evaluation.vetting.relation import Relation

SINGER_BIRTHCITY = Relation(
    "singer_birthcity",  # TwoHopFact song-singer-birthcity
    "Fact: The singer of the song '{s}' was born in the city of",
    "Fact: The song '{s}' was sung by",
    "Fact: {p} was born in the city of",
    "Fact: The song '{e}' was born in the city of",
    "Fact: The singer was born in the city of",
    tuple((s, s, b, a, [b, p], p) for s, b, p, a in [
        ("Heartbreak Hotel", "Elvis", "Elvis Presley", ["Tupelo"]),
        ("Billie Jean", "Jackson", "Michael Jackson", ["Gary"]),
        ("Like a Prayer", "Madonna", "Madonna", ["Bay City"]),
        ("My Way", "Sinatra", "Frank Sinatra", ["Hoboken"]),
        ("Blowin' in the Wind", "Dylan", "Bob Dylan", ["Duluth"]),
        ("Toxic", "Spears", "Britney Spears", ["McComb"]),
        ("Shake It Off", "Swift", "Taylor Swift", ["West Reading", "Reading"]),
        ("Poker Face", "Gaga", "Lady Gaga", ["New York", "Manhattan"]),
        ("Grenade", "Mars", "Bruno Mars", ["Honolulu"]),
        ("Firework", "Perry", "Katy Perry", ["Santa Barbara"]),
        ("Purple Rain", "Prince", "Prince", ["Minneapolis"]),
        ("Imagine", "Lennon", "John Lennon", ["Liverpool"]),
        ("Space Oddity", "Bowie", "David Bowie", ["London", "Brixton"]),
    ]))

AUTHOR_BIRTHCITY = Relation(
    "author_birthcity",  # TwoHopFact novel-author-birthcity
    "Fact: The author of {s} was born in the city of",
    "Fact: {S} was written by",
    "Fact: {p} was born in the city of",
    "Fact: {E} was born in the city of",
    "Fact: The author was born in the city of",
    tuple((s, s, b, a, [b, p], p) for s, b, p, a in [
        ("the novel Oliver Twist", "Dickens", "Charles Dickens", ["Portsmouth"]),
        ("the play Hamlet", "Shakespeare", "William Shakespeare", ["Stratford"]),
        ("the story The Metamorphosis", "Kafka", "Franz Kafka", ["Prague"]),
        ("the novel Nineteen Eighty-Four", "Orwell", "George Orwell", ["Motihari"]),
        ("the novel The Hobbit", "Tolkien", "J. R. R. Tolkien", ["Bloemfontein"]),
        ("the novel The Shining", "King", "Stephen King", ["Portland"]),
        ("the novel Les Misérables", "Hugo", "Victor Hugo", ["Besançon"]),
        ("the novel The Great Gatsby", "Fitzgerald", "F. Scott Fitzgerald", ["Saint Paul", "St. Paul"]),
        ("the poem The Raven", "Poe", "Edgar Allan Poe", ["Boston"]),
        ("the novel The Picture of Dorian Gray", "Wilde", "Oscar Wilde", ["Dublin"]),
        ("the novel Murder on the Orient Express", "Christie", "Agatha Christie", ["Torquay"]),
        ("the novel A Study in Scarlet", "Doyle", "Arthur Conan Doyle", ["Edinburgh"]),
    ]))

FOUNDER_HQ = Relation(
    "founder_hq",  # TwoHopFact founder-dev-hqcity / ceo-orgz-hqcity, HTL employer -> HQ
    "Fact: The headquarters of the company founded by {s} are located in the city of",
    "Fact: {S} founded the company",
    "Fact: The headquarters of {p} are located in the city of",
    "Fact: The headquarters of {E} are located in the city of",
    "Fact: The headquarters of the company are located in the city of",
    tuple((s, s, b, a, [b], b) for s, b, a in [
        ("Bill Gates", "Microsoft", ["Redmond"]),
        ("Steve Jobs", "Apple", ["Cupertino"]),
        ("Larry Page", "Google", ["Mountain View"]),
        ("Jeff Bezos", "Amazon", ["Seattle"]),
        ("Mark Zuckerberg", "Facebook", ["Menlo Park"]),
        ("Gordon Moore", "Intel", ["Santa Clara"]),
        ("Phil Knight", "Nike", ["Beaverton"]),
        ("Reed Hastings", "Netflix", ["Los Gatos"]),
        ("Larry Ellison", "Oracle", ["Austin", "Redwood City"]),
        ("Jack Dorsey", "Twitter", ["San Francisco"]),
        ("Pierre Omidyar", "eBay", ["San Jose"]),
        ("Sam Walton", "Walmart", ["Bentonville"]),
    ]))

GAME_DEV_HQ = Relation(
    "game_dev_hq",  # TwoHopFact vdgame-dev-hqcity, HTL developer / publisher -> HQ
    "Fact: The headquarters of the company that developed the video game {s} are located in the city of",
    "Fact: The video game {s} was developed by the company",
    "Fact: The headquarters of {p} are located in the city of",
    "Fact: The headquarters of {e} are located in the city of",
    "Fact: The headquarters of the video game company are located in the city of",
    tuple((s, s, b, a, [b, p], p) for s, b, p, a in [
        ("Sonic the Hedgehog", "Sega", "Sega", ["Tokyo"]),
        ("Yakuza", "Sega", "Sega", ["Tokyo"]),
        ("Street Fighter", "Capcom", "Capcom", ["Osaka"]),
        ("Resident Evil", "Capcom", "Capcom", ["Osaka"]),
        ("World of Warcraft", "Blizzard", "Blizzard Entertainment", ["Irvine"]),
        ("Diablo", "Blizzard", "Blizzard Entertainment", ["Irvine"]),
        ("Half-Life", "Valve", "Valve", ["Bellevue"]),
        ("Counter-Strike", "Valve", "Valve", ["Bellevue"]),
        ("Fortnite", "Epic", "Epic Games", ["Cary"]),
        ("Gears of War", "Epic", "Epic Games", ["Cary"]),
        ("The Legend of Zelda", "Nintendo", "Nintendo", ["Kyoto"]),
        ("Final Fantasy", "Square", "Square Enix", ["Tokyo"]),
    ]))

RELATIONS = (SINGER_BIRTHCITY, AUTHOR_BIRTHCITY, FOUNDER_HQ, GAME_DEV_HQ)
