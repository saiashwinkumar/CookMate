"""Beginner definitions reviewed against the culinary index; see docs/cooking-assistance.md."""

import re

# Each key is the display term and a pattern for common inflections or spellings.
_ENTRIES = [
    ('Al dente', r'al dente', 'Cooked through but still slightly firm when you bite it.'),
    ('Bain-marie', r'bain[- ]marie|water bath', 'A container of hot water that heats a second container gently and evenly.'),
    ('Bake', r'bak(?:e|es|ed|ing)', 'Cook with the dry heat of an oven.'),
    ('Baste', r'bast(?:e|es|ed|ing)', 'Spoon or brush cooking juices, fat or sauce over food as it cooks.'),
    ('Batter', r'batters?', 'A pourable or spreadable mixture, often made with flour and liquid.'),
    ('Blanch', r'blanch(?:es|ed|ing)?', 'Cook briefly in boiling water, often followed by cooling to stop the cooking.'),
    ('Blind-bake', r'blind[- ]bak(?:e|es|ed|ing)', 'Bake a pastry shell before adding its filling.'),
    ('Boil', r'boil(?:s|ed|ing)?', 'Heat liquid until bubbles rise actively throughout it.'),
    ('Braise', r'brais(?:e|es|ed|ing)', 'Cook slowly with a small amount of liquid, usually in a covered pot.'),
    ('Brine', r'brin(?:e|es|ed|ing)', 'Soak food in salted water.'),
    ('Broil', r'broil(?:s|ed|ing)?', 'Cook with strong heat coming from above the food.'),
    ('Brown', r'brown(?:s|ed|ing)?', 'Cook the surface until it turns brown and develops flavour.'),
    ('Caramelize', r'carameli[sz](?:e|es|ed|ing|ation)', 'Heat sugars until they darken and develop a deeper flavour.'),
    ('Chiffonade', r'chiffonade', 'Stack and roll leaves, then slice the roll into thin ribbons.'),
    ('Chop', r'chop(?:s|ped|ping)?', 'Cut food into pieces of roughly similar size.'),
    ('Coagulate', r'coagulat(?:e|es|ed|ing|ion)', 'Turn loose proteins into a firmer mass, as when an egg sets.'),
    ('Cream', r'cream(?:ing|ed) (?:the )?(?:butter|sugar)|cream (?:the )?butter', 'Beat softened fat with sugar until the mixture looks lighter and smoother.'),
    ('Curdle', r'curdl(?:e|es|ed|ing)', 'Separate into lumps and liquid, as milk can when acid or heat is added.'),
    ('Deep-fry', r'deep[- ]fr(?:y|ies|ied|ying)', 'Cook food fully submerged in hot oil.'),
    ('Deglaze', r'deglaz(?:e|es|ed|ing)', 'Add liquid to a pan and loosen the browned bits stuck to its bottom.'),
    ('Dice', r'dic(?:e|es|ed|ing)', 'Cut into small cubes of a similar size.'),
    ('Dredge', r'dredg(?:e|es|ed|ing)', 'Lightly coat food in a dry ingredient such as flour.'),
    ('Emulsify', r'emulsif(?:y|ies|ied|ying)|emulsion', 'Disperse one liquid in another, such as oil in water, to make an even mixture.'),
    ('Ferment', r'ferment(?:s|ed|ing|ation)?', 'Let microorganisms change the food, as when dosa batter becomes tangy and airy.'),
    ('Fold', r'fold(?:s|ed|ing)? (?:in|into|through|gently)|gently fold', 'Combine gently by lifting the mixture from underneath and turning it over.'),
    ('Fry', r'fr(?:y|ies|ied|ying)', 'Cook food in hot fat or oil.'),
    ('Garnish', r'garnish(?:es|ed|ing)?', 'Finish the dish with a small addition for flavour, texture or appearance.'),
    ('Gelatinize', r'gelatini[sz](?:e|es|ed|ing|ation)', 'Heat starch with water so it swells and thickens the mixture.'),
    ('Grate', r'grat(?:e|es|ed|ing)', 'Rub food against a grater to make small shreds or flakes.'),
    ('Grill', r'grill(?:s|ed|ing)?', 'Cook with strong direct heat, typically on a grate.'),
    ('Julienne', r'julienne', 'Cut into thin matchstick-shaped strips.'),
    ('Knead', r'knead(?:s|ed|ing)?', 'Press and fold dough repeatedly until it becomes smooth.'),
    ('Marinate', r'marinat(?:e|es|ed|ing|ion)', 'Let food sit in a seasoned mixture before cooking.'),
    ('Mince', r'minc(?:e|es|ed|ing)', 'Cut food into very small pieces.'),
    ('Parboil', r'parboil(?:s|ed|ing)?', 'Boil partway so the food can finish cooking by another method.'),
    ('Pickle', r'pickl(?:e|es|ed|ing)', 'Preserve or flavour food in an acidic liquid or salty brine.'),
    ('Poach', r'poach(?:es|ed|ing)?', 'Cook gently in hot liquid with little or no bubbling.'),
    ('Pressure-cook', r'pressure[- ]cook(?:s|ed|ing)?', 'Cook in a sealed cooker where steam pressure raises the cooking temperature.'),
    ('Proof', r'proof(?:s|ed|ing)? (?:the )?(?:dough|yeast)|(?:dough|yeast) (?:to )?proof', 'Let yeast dough rise, or check that yeast is active before using it.'),
    ('Purée', r'pur[ée]e(?:s|d|ing)?', 'Blend or mash food until it forms a smooth mixture.'),
    ('Reduce', r'reduc(?:e|es|ed|ing) (?:the )?(?:liquid|sauce|gravy|stock|volume)', 'Simmer a liquid so water evaporates and the flavour becomes more concentrated.'),
    ('Render', r'render(?:s|ed|ing)? (?:the )?fat', 'Heat a fatty ingredient to release its liquid fat.'),
    ('Roast', r'roast(?:s|ed|ing)?', 'Cook in dry heat until the food cooks through and develops colour or aroma.'),
    ('Rolling boil', r'rolling boil', 'A vigorous boil with large bubbles that keep rising even when you stir.'),
    ('Roux', r'roux', 'A cooked mixture of flour and fat used to thicken liquids.'),
    ('Sauté', r'saut[ée](?:s|d|ed|ing)?|saut[ée]eing', 'Cook food in a little oil over heat while stirring.'),
    ('Scald', r'scald(?:s|ed|ing)? (?:the )?milk', 'Heat milk until it is nearly boiling.'),
    ('Sear', r'sear(?:s|ed|ing)?', 'Brown the surface quickly over high heat.'),
    ('Shallow-fry', r'shallow[- ]fr(?:y|ies|ied|ying)', 'Cook in enough hot oil to cover part of the food, turning it as needed.'),
    ('Simmer', r'simmer(?:s|ed|ing)?', 'Cook in liquid with small, gentle bubbles.'),
    ('Skim', r'skim(?:s|med|ming)? (?:off|the)', 'Lift foam or excess fat off the surface of a liquid.'),
    ('Slurry', r'slurr(?:y|ies)', 'A starch mixed with cool liquid before it is added to thicken a hot dish.'),
    ('Sprout', r'sprout(?:s|ed|ing)?', 'Let a seed or bean begin to grow a small shoot.'),
    ('Steam', r'steam(?:s|ed|ing)?', 'Cook food using vapour from hot water.'),
    ('Stew', r'stew(?:ed|ing)?', 'Cook pieces of food slowly in liquid until tender.'),
    ('Stir-fry', r'stir[- ]fr(?:y|ies|ied|ying)', 'Cook quickly in a hot pan while moving the food frequently.'),
    ('Temper chocolate', r'temper(?:s|ed|ing)? (?:the )?(?:(?:dark|milk|white) )?chocolate', 'Heat, cool and gently rewarm chocolate to help it set shiny and firm.'),
    ('Temper spices', r'temper(?:s|ed|ing)? (?:the )?(?:spices|mustard seeds|cumin seeds|curry leaves)|tempering(?! (?:the )?(?:(?:dark|milk|white) )?chocolate)|tadka', 'Briefly heat spices in oil or ghee to release their flavour.'),
    ('Toast', r'toast(?:s|ed|ing)?', 'Heat the surface of food until it develops colour and aroma.'),
    ('Whisk', r'whisk(?:s|ed|ing)?', 'Beat quickly to combine ingredients or incorporate air.'),
    ('Wilt', r'wilt(?:s|ed|ing)?', 'Cook leafy vegetables until they soften and shrink.'),
    ('Zest', r'zest(?:s|ed|ing)?', 'Remove the colourful outer citrus peel, leaving the bitter white layer behind.'),
]

_PATTERNS = [(term, re.compile(r'(?<!\w)(?:' + pattern + r')(?!\w)', re.I), definition)
             for term, pattern, definition in _ENTRIES]


def terms_in(text):
    """Return definitions in reading order, preferring specific overlapping terms."""
    matches = [(match.start(), match.end(), term, definition)
               for term, pattern, definition in _PATTERNS for match in pattern.finditer(text)]
    matches.sort(key=lambda match: (match[0], -(match[1] - match[0])))
    results, seen, end = [], set(), -1
    for start, stop, term, definition in matches:
        if start < end:
            continue
        end = stop
        if term not in seen:
            results.append({'term': term, 'definition': definition})
            seen.add(term)
    return results
