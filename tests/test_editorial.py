import json

from src.config import settings
from src.ingestion.editorial import passages, quantities
from src.tools.editorial import VERSION, cache_path, display_content, neutral_text, text_key, text_template


def test_edited_display_preserves_source_quotes_and_optional_preference(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    original = 'I prefer to pass the soaked tamarind through a strainer.'
    edited = 'The recipe author recommends passing the soaked tamarind through a strainer.'
    cache_path().write_text(json.dumps({'version': VERSION, 'texts': {text_key(original): edited}}))
    source = {'instructions': [{'step_id': 8, 'action': original,
                               'source_instruction_refs': [{'position': 8, 'quote': original}]}],
              'extras': {'faqs': [{'answer': original, 'sources': [{'quote': original}]}]}}
    shown = display_content(source)
    assert shown['instructions'][0]['action'] == edited
    assert shown['instructions'][0]['step_id'] == 8
    assert shown['instructions'][0]['source_instruction_refs'][0]['quote'] == original
    assert shown['extras']['faqs'][0]['answer'] == edited
    assert source['instructions'][0]['action'] == original
    assert list(passages(source)) == [original, original]
    assert display_content({'role': 'user', 'content': original})['content'] == original
    assert display_content({'role': 'assistant', 'content': original})['content'] == edited


def test_editorial_quantity_check_keeps_examples_and_fractions():
    assert quantities('I added ½ cup water, then 2 tsp oil.') == quantities(
        'In the source preparation, ½ cup water and 2 tsp oil were added.')
    assert quantities('I added ½ cup water.') != quantities('Add 1 cup water.')


def test_edited_examples_follow_the_current_serving_amount(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    original = 'I added ½ cup water.'
    edited = 'In the source preparation, ½ cup water was used.'
    cache_path().write_text(json.dumps({'version': VERSION, 'texts': {},
        'templates': {text_key(text_template(original)): text_template(edited)}}))
    assert neutral_text('I added 1 cup water.') == 'In the source preparation, 1 cup water was used.'
