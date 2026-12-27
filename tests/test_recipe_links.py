"""Related dishes resolve to ready catalog recipes without fuzzy name guesses."""
from types import SimpleNamespace

from src.retrieval.india import resolve_dish_links


def listing(name, source, *, complementary=(), alternatives=()):
    return SimpleNamespace(card={'recipe_name':name}, detail={'source':source, 'extras':{
        'complementary_dishes':list(complementary), 'alternative_dishes':list(alternatives),
    }})


def dish(title, url, rid=None):
    return {'title':title, 'url':url, 'catalog_recipe_id':rid}


def test_related_links_resolve_cross_publisher_names_and_urls_only_for_ready_recipes():
    companions = [dish('Idli','https://other.example/idli-recipe/'),
                  dish('Vada','https://other.example/medu-vada-recipe-how-to/'),
                  dish('Rava Dosa','https://other.example/rava-dosa-recipe/','not-ready'),
                  dish('Unknown bread','https://other.example/unknown-bread/','old-catalog')]
    alternatives = [dish('Chutney','https://a.example/chutney-recipe/','parent')]
    catalog = SimpleNamespace(recipes={'parent':True,'idli':True,'vada':True}, listings={
        'parent':listing('Chutney Recipe','https://a.example/chutney-recipe/',complementary=companions, alternatives=alternatives),
        'idli':listing('Idli Recipe (Idli Batter Recipe)','https://b.example/idli-batter/'),
        'vada':listing('Medu Vada Recipe','https://b.example/medu-vada/'),
        'not-ready':listing('Rava Dosa Recipe','https://b.example/rava-dosa/'),
    })
    resolve_dish_links(catalog)
    assert [d['catalog_recipe_id'] for d in companions] == ['idli','vada',None,None]
    assert alternatives[0]['catalog_recipe_id'] is None


def test_exact_url_wins_and_ambiguous_names_or_similar_dishes_are_not_guessed():
    companions = [dish('Idli','https://other.example/idli/'),
                  dish('Idli','https://a.example/idli/'),
                  dish('Sambar','https://other.example/sambar/')]
    catalog = SimpleNamespace(recipes={'parent':True,'idli-a':True,'idli-b':True,'udupi':True}, listings={
        'parent':listing('Chutney Recipe','https://a.example/chutney/',complementary=companions),
        'idli-a':listing('Idli Recipe','https://a.example/idli/'),
        'idli-b':listing('Idli Recipe','https://b.example/idli/'),
        'udupi':listing('Udupi Sambar Recipe','https://a.example/udupi-sambar/'),
    })
    resolve_dish_links(catalog)
    assert [d['catalog_recipe_id'] for d in companions] == [None,'idli-a',None]


def test_similar_recipes_use_normalized_cosine_top_two_and_available_ids():
    import numpy as np
    from src.retrieval.ranking import similar_recipe_ids
    vectors = {'current':np.array([3.,0.]), 'closest':np.array([8.,0.]),
               'second':np.array([.8,.6]), 'third':np.array([.6,.8]),
               'orthogonal':np.array([0.,1.]), 'old-catalog':np.array([1.,0.])}
    available = ['current','third','second','closest','orthogonal']
    results = similar_recipe_ids('current', available, vectors)
    assert [row['id'] for row in results] == ['closest','second']
    assert abs(results[0]['score'] - 1.) < 1e-9
    assert abs(results[1]['score'] - .8) < 1e-9


def test_unique_dish_threshold_and_invalid_or_missing_vectors():
    import numpy as np
    from src.retrieval.ranking import similar_recipe_ids
    vectors = {'current':np.array([1.,0.]), 'boundary':np.array([1.,np.sqrt(3.)]),
               'low':np.array([0.,1.]), 'zero':np.zeros(2), 'invalid':np.array([float('nan'),0.]),
               'dimension':np.ones(3)}
    assert similar_recipe_ids('current', list(vectors), vectors, threshold=.5) == []
    assert similar_recipe_ids('missing', list(vectors), vectors) == []
    assert similar_recipe_ids('zero', list(vectors), vectors) == []
