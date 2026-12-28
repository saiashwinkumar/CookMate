import json

import numpy as np

from src.config import settings
from src.ingestion.extras import recipe_fingerprint
from src.ingestion.recipe_faq import evidence_for, select_faqs
from src.retrieval.catalog import RecipeCatalog
from src.schemas.recipe_faq import DraftAnswer, Verdict
from src.schemas.state import initialise_cookmate_state
from src.tools.history import RecipeHistory, export_history
from src.tools.recipe_faq import FAQ_POLICY_VERSION, cache_path, generated_reply, public_faqs, similar_faq
from src.workflows.events import cook
from tests.fixtures import _version_example


def test_faq_review_weighting_and_source_validation():
    review = Verdict(id=1, usefulness=96, correctness=84, evidence=80,
                     relevance=70, clarity=70, safety='pass', support='grounded', reason='Supported.')
    assert review.score == 82
    answer = DraftAnswer(id=1, answer='Cook over medium heat until the top sets.',
                         evidence_ids=['C1', 'A1'], inferred=False)
    bundle = [{'id': 'C1', 'kind': 'comparable_recipe'}, {'id': 'A1', 'kind': 'source_recipe'}]
    assert [source['id'] for source in evidence_for(answer, bundle)] == ['A1', 'C1']
    assert evidence_for(answer.model_copy(update={'evidence_ids': ['A2']}), bundle) == []
    assert evidence_for(answer.model_copy(update={'answer': 'Add bleach to the batter.'}), bundle) == []


def test_faq_selection_deduplicates_against_publisher_and_balances_categories():
    questions = [
        ('What can replace the onions?', 'substitution', 93, [1., 0., 0.]),
        ('Can I leave the onions out?', 'substitution', 91, [1., 0., 0.]),
        ('How can I avoid sticking?', 'troubleshooting', 89, [0., 1., 0.]),
        ('How long should I chill the batter?', 'preparation_storage', 88, [0., 0., 1.]),
    ]
    entries = [{'question': q, 'category': cat, 'quality_score': score} for q, cat, score, _ in questions]
    vectors = {q: np.array(vector) for q, _, _, vector in questions}
    vectors['How do I prevent sticking?'] = np.array([0., 1., 0.])
    selected = select_faqs(entries, vectors, ['How do I prevent sticking?'])
    assert [entry['question'] for entry in selected] == [questions[0][0], questions[3][0]]


def test_reviewed_answers_are_available_exactly_and_as_semantic_evidence(monkeypatch):
    question = 'How do I know when the edges are set?'
    entry = {'question': question, 'answer': 'The edges should lift cleanly.',
             'vector': [1., 0.], 'step_scores': {'7': .9}}
    assert generated_reply([entry], 'How do I know when the edges are set') == entry
    assert public_faqs([entry]) == [{'question': question, 'answer': entry['answer']}]
    def embed(texts, **options):
        return {text: np.array([1., 0.] if 'edges' in text else [0., 1.]) for text in texts}
    monkeypatch.setattr('src.retrieval.embeddings.unit_vectors', embed)
    assert similar_faq([entry], 'What do set edges look like?') == entry
    assert similar_faq([entry], 'Can I freeze it?') is None


def test_clicking_a_reviewed_cooking_question_uses_the_cached_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    recipe, _ = _version_example()
    history = RecipeHistory(recipe, recipe_id=42)
    history.approve()
    state = initialise_cookmate_state('faq-test')
    state.update(phase='final_review', recipe_history=export_history(history), target_servings=4,
                 checklist_for={'recipe_id': 42, 'version': 0})
    catalog = RecipeCatalog(recipes={42: recipe}, cooking_methods={42: [recipe]})
    path = cache_path(42)
    path.parent.mkdir()
    question = 'What should the batter look like?'
    answer = 'It should flow slowly from a spoon.'
    path.write_text(json.dumps({
        'signature': [FAQ_POLICY_VERSION], 'embedding_model': settings.EMBEDDING_MODEL,
        'method': recipe.method_id, 'recipe_fingerprint': recipe_fingerprint(recipe),
        'entries': [{'question': question, 'answer': answer, 'sources': []}],
    }))
    state = cook(state, 'start_cooking', catalog=catalog, recipe_id=42, version=0)
    result = cook(state, 'user_message', catalog=catalog, message=question)
    assert result['response']['message'] == answer
    assert 'complete_step' in result['response']['available_actions']
    assert not result.get('pending_proposal')
