import re, json, hashlib
from uuid import uuid5, NAMESPACE_URL

CATEGORIES = [
    "Curries and vegetable sides",
    "Breakfast and tiffin",
    "Rice dishes",
    "Dal, sambar and rasam",
    "Snacks",
    "Chutneys and accompaniments",
    "Desserts",
]
QUOTAS = [25, 20, 15, 15, 10, 10, 5]


def clean(s):
    return " ".join(s.replace("\u200b", "").split())


def recipe_record(d, category):
    title = clean(d["title"])
    url = d.get("canonical_url") or d["source_url"]
    source = "Swasthi" if "indianhealthyrecipes.com" in url else "Dassana"
    ingredients = [clean(t) for t in d["ingredients"]]
    steps = [clean(t) for t in d["instructions_list"] if clean(t)]
    method = " ".join(steps).lower()
    methods = [
        k
        for k, v in {
            "pressure cook": "pressure cook",
            "instant pot": "instant pot",
            "air fry": "air fry",
            "deep fry": "deep fry",
            "pan fry": "pan fry",
            "stir fry": "stir fry",
            "roast": "roast",
            "bake": "bake",
            "soak": "soak",
            "ferment": r"ferment",
            "grind": "grind",
            "blend": "blend",
            "knead": "knead",
            "boil": "boil",
            "steam": r"\bsteam\b",
            "temper": r"\btemper\b|tadka",
            "sauté": "saut",
            "simmer": "simmer",
            "marinate": "marinat",
            "grill": "grill",
        }.items()
        if re.search(v, method)
    ]
    names = [
        re.sub(
            r"^(?:(?:[\d¼½¾⅓⅔⅛⅜⅝⅞⅕⅖⅗⅘⅙⅚./– -]+|teaspoons?|tablespoons?|tsp|tbsp|grams?|cups?|to|medium|large|small|ml|kg|inch|g)\b\s*)+",
            "",
            t,
            flags=re.I,
        )
        or t
        for t in ingredients
    ]
    names = [clean(re.sub(r"\([^()]*\)", "", t)) or t for t in names]
    content = (
        f"{title}\nIndian {category}. {d.get('cuisine') or ''}\n"
        + ", ".join(names)
        + "\n"
        + ", ".join(methods)
    )
    sid = str(uuid5(NAMESPACE_URL, url))
    rev = hashlib.sha256(
        json.dumps([d["ingredients"], steps], ensure_ascii=False).encode()
    ).hexdigest()
    return dict(
        id=sid,
        key=url,
        title=title,
        source=source,
        author=d.get("author"),
        url=url,
        revision_id=rev,
        category=category,
        cuisine=d.get("cuisine"),
        ingredients=ingredients,
        yield_text=d.get("yields"),
        minutes=d.get("total_time"),
        prep_minutes=d.get("prep_time"),
        cook_minutes=d.get("cook_time"),
        step_count=len(steps),
        method_mentions=methods,
        rating=d.get("ratings"),
        rating_count=d.get("ratings_count"),
        text=content,
    )
