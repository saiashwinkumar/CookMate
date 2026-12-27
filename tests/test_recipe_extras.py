from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError
import pytest
from qdrant_client import QdrantClient

from cookmate_india import import_local
from src.config import settings
from src.ingestion.india import document, read_manifest
from src.ingestion.india import ingest
from src.ingestion.guided import validate_ready
from src.ingestion.extras import (
    attach_extras, build_extras, index_tips, load_page, load_saved_extras,
    parse_page, prepare_extras,
)
from src.retrieval.catalog import load_catalog
from src.retrieval.india import search_recipe_extras
from src.retrieval.qdrant import index_docs
from src.schemas.recipe_extras import EXTRA_FIELDS, ExtrasSelection, RecipeExtras
from tests.fixtures import _sample_chilli_rice


@pytest.fixture
def source():
    rows = read_manifest()
    row = rows[0]
    recipe = validate_ready(_sample_chilli_rice())
    recipe.recipe.name = row['title']
    recipe.metadata.source = row['url']
    recipe.metadata.revision_id = row['revision_id']
    recipe.instructions[0].action = 'Warm the rice over low heat until tender.'
    html = f'''<html><nav><p>Serve with <a href="/noise/">noise</a></p></nav>
    <div class="entry-content">
    <p>Serve this dish with <a href="/roti-recipe/">roti</a>.</p>
    <p>Instead, try the alternative recipe <a href="{rows[100]['url']}">Kadai Paneer</a>.</p>
    <h2 id="method">How to cook (Stepwise Photos)</h2>
    <p>1. Warm the rice over low heat until tender.</p>
    <figure><img src="data:image/gif;base64,x" data-lazy-src="/images/step-1.jpg"
       alt="Rice in a pan"><noscript><img src="/images/step-1.jpg"></noscript>
       <figcaption>The rice in the pan.</figcaption></figure>
    <h2 id="tips">Pro Tips</h2>
    <ul><li>Use fresh spices for the best flavour.</li><li>Do not overheat the pan.</li></ul>
    <h2 id="storage">Storage</h2><p>Store leftovers in an airtight container. Reheat gently before serving.</p>
    <p>Store-bought paneer can be used. Frozen paneer needs to be soaked before cooking.</p>
    <h2 id="faq">Questions Readers Ask</h2><h3>Can I make this early?</h3>
    <p>Yes, prepare it in advance and refrigerate it.</p>
    <div class="custom-related-wrapper"><p>You can also try this recipe <a href="/noise/">noise</a>.</p></div>
    </div>
    <script type="application/ld+json">{{"@context":"https://schema.org","@type":"FAQPage",
      "mainEntity":[{{"@type":"Question","name":"Can I change the garnish?",
      "acceptedAnswer":{{"@type":"Answer","text":"<p>Use the garnish listed in the source.</p>"}}}},
      {{"@type":"Question","name":"Can I make this early?","acceptedAnswer":{{"@type":"Answer","text":"Yes."}}}}]}}</script>
    </html>'''
    metadata = {'source_url': row['url'], 'page_hash': sha256(html.encode()).hexdigest(),
                'fetched_at': datetime.now(timezone.utc).isoformat()}
    return row, recipe, html, metadata


def test_parser_all_fields_provenance_photos_and_relationships(source):
    row, recipe, html, metadata = source
    page = parse_page(html, row['url'])
    result = build_extras(row, recipe, page, metadata)
    assert all(isinstance(getattr(result, field), list) for field in EXTRA_FIELDS)
    assert len(result.complementary_dishes) == 1
    assert result.complementary_dishes[0].catalog_recipe_id is None
    assert str(result.alternative_dishes[0].catalog_recipe_id) == read_manifest()[100]['id']
    assert len(result.step_images) == 1
    image = result.step_images[0]
    assert str(image.image_url).endswith('/images/step-1.jpg')
    assert image.caption == 'The rice in the pan.' and image.alt_text == 'Rice in a pan'
    assert image.step_ids == [10] and image.association == 'exact_text'
    assert len(result.faqs) == 2
    assert next(f.answer for f in result.faqs if f.question == 'Can I make this early?') == 'Yes, prepare it in advance and refrigerate it.'
    assert {tip.category for tip in result.pro_tips} >= {'ingredients', 'technique'}
    assert {'Store leftovers in an airtight container.', 'Reheat gently before serving.'} <= {tip.text for tip in result.storage_tips}
    assert all('Store-bought' not in tip.text and 'Frozen paneer' not in tip.text for tip in result.storage_tips)
    assert 'noise' not in result.model_dump_json()
    for field in EXTRA_FIELDS:
        for item in getattr(result, field):
            assert item.sources
            for ref in item.sources:
                assert ref.quote == page.blocks[ref.block_id]['text']
                assert str(ref.url).startswith(row['url'])
    empty = RecipeExtras(**result.model_dump(exclude=set(EXTRA_FIELDS)))
    assert all(getattr(empty, field) == [] for field in EXTRA_FIELDS)


def test_ungrounded_llm_ids_and_urls_are_rejected(source):
    row, recipe, html, metadata = source
    page = parse_page(html, row['url'])
    with pytest.raises(ValueError, match='Ungrounded'):
        build_extras(row, recipe, page, metadata, [ExtrasSelection(pro_tips=[{'block_id':'invented'}])])
    with pytest.raises(ValidationError):
        ExtrasSelection.model_validate({'serving_blocks':[], 'generated_advice':'Use an invented amount'})


def test_parser_refresh_preserves_grounded_model_annotations_and_partial_cache(source, tmp_path, monkeypatch):
    row, recipe, html, metadata = source
    html = html.replace('<div class="entry-content">', '<div class="entry-content"><img class="wp-post-image" src="/finished.jpg" alt="The finished dish"><p>The dish tastes richer with toasted sesame.</p>')
    metadata = {**metadata, 'page_hash':sha256(html.encode()).hexdigest()}
    page = parse_page(html, row['url'])
    bid = next(bid for bid, block in page.blocks.items() if 'tastes richer' in block['text'])
    previous = build_extras(row, recipe, page, metadata,
                            [ExtrasSelection(pro_tips=[{'block_id':bid,'category':'ingredients'}])],
                            llm_status='partial', warnings=['An earlier unsupported selection was omitted.'])
    previous.extraction_version = 'publisher-extras-3'
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    directory = tmp_path / 'extras'; directory.mkdir()
    (directory / (row['id']+'.json')).write_text(previous.model_dump_json())
    with patch('src.ingestion.extras.load_page', return_value=(html, metadata)), \
         patch('src.ingestion.extras.structured', side_effect=AssertionError('No model calls')):
        result = prepare_extras(row, recipe, use_llm=False)
        assert any('tastes richer' in tip.text for tip in result.pro_tips)
        assert result.llm_status == 'partial' and result.warnings == previous.warnings
        assert sum(image.purpose == 'finished' for image in result.step_images) == 1
        with patch('src.ingestion.extras.build_extras', side_effect=AssertionError('Reuse the partial parser cache')):
            assert prepare_extras(row, recipe, use_llm=False) == result
    result = build_extras(row, recipe, page, metadata)
    altered = result.model_dump(mode='json')
    altered['pro_tips'][0]['sources'][0]['url'] = 'https://example.com/unrelated'
    with pytest.raises(ValueError, match='cite this publisher page'):
        RecipeExtras.model_validate(altered)
    altered = result.model_dump(mode='json')
    altered['step_images'][0]['image_url'] = 'javascript:alert(1)'
    with pytest.raises(ValidationError):
        RecipeExtras.model_validate(altered)
    altered = result.model_dump(mode='json')
    altered['pro_tips'][0]['text'] = 'An invented piece of advice.'
    with pytest.raises(ValueError, match='verbatim source text'):
        RecipeExtras.model_validate(altered)
    q1, answers1 = page.faqs[0]
    q2, answers2 = page.faqs[1]
    with pytest.raises(ValueError, match='different source question|not adjacent'):
        build_extras(row, recipe, page, metadata,
            [ExtrasSelection(faqs=[{'question_block_id':q1, 'answer_block_ids':answers2}])])
    # A page photo beside different prose must not borrow the page's numeric step number.
    unrelated = html.replace('1. Warm the rice over low heat until tender.', '1. Place the serving plate on the table.')
    result = build_extras(row, recipe, parse_page(unrelated, row['url']), metadata)
    assert result.step_images[0].step_ids == [] and result.step_images[0].association == 'unmatched'


def test_local_llm_cache_resume_and_bad_batch_retry(source, tmp_path, monkeypatch):
    row, recipe, html, metadata = source
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    monkeypatch.setattr(settings, 'INGESTION_LLM_PROVIDER', 'ollama')
    with patch('src.ingestion.extras.load_page', return_value=(html,metadata)):
        with patch('src.ingestion.extras.structured', return_value=ExtrasSelection(pro_tips=[{'block_id':'not-in-page'}])):
            partial = prepare_extras(row, recipe)
        assert partial.llm_status == 'partial' and partial.warnings
        assert not list((tmp_path/'extras'/row['id']/'selections').glob('*.json'))
        with patch('src.ingestion.extras.structured', return_value=ExtrasSelection()) as model:
            complete = prepare_extras(row, recipe)
            assert complete.llm_status == 'complete' and model.call_count > 0
        with patch('src.ingestion.extras.structured', side_effect=AssertionError('No repeated model call')):
            assert prepare_extras(row, recipe) == complete
        assert load_saved_extras(row) == complete
        changed = {**metadata, 'page_hash': 'a'*64}
        with patch('src.ingestion.extras.load_page', return_value=(html,changed)), patch('src.ingestion.extras.structured', return_value=ExtrasSelection()) as model:
            refreshed = prepare_extras(row, recipe)
            assert model.call_count == 0 and refreshed.page_hash != complete.page_hash
        edited_html = html.replace('Use fresh spices', 'Use freshly ground spices')
        edited = {**metadata, 'page_hash': sha256(edited_html.encode()).hexdigest()}
        with patch('src.ingestion.extras.load_page', return_value=(edited_html,edited)), patch('src.ingestion.extras.structured', return_value=ExtrasSelection()) as model:
            prepare_extras(row, recipe)
            assert model.call_count > 0
        changed_revision = dict(row, revision_id='a new source revision')
        assert load_saved_extras(changed_revision) is None


def test_html_cache_line_endings_integrity_and_revision_check(source, tmp_path, monkeypatch):
    row, recipe, html, metadata = source
    monkeypatch.setattr(import_local, 'CACHE', tmp_path)
    html = html.replace('\n', '\r\n')
    metadata = import_local.cache_page(row['url'], html)
    fake_scraper = SimpleNamespace(to_json=lambda: {'source_url':row['url']})
    with patch('recipe_scrapers.scrape_html', return_value=fake_scraper), patch.object(import_local, 'validate_card') as validate:
        with patch.object(import_local, 'fetch_html', side_effect=AssertionError('No repeated download')):
            text, saved = load_page(row)
            assert text == html and saved['page_hash'] == metadata['page_hash']
            validate.assert_called_once()
        path = tmp_path/'pages'/row['id']/(metadata['page_hash']+'.html')
        path.write_text('corrupt HTML')
        with patch.object(import_local, 'fetch_html', return_value=html) as fetch:
            load_page(row)
            fetch.assert_called_once_with(row['url'])
        with patch.object(import_local, 'validate_card', side_effect=ValueError('Source card has changed')):
            with pytest.raises(ValueError, match='Source card has changed'):
                load_page(row)


def test_payload_only_updates_tip_scope_and_catalog_readback(source):
    row, recipe, html, metadata = source
    extras = build_extras(row, recipe, parse_page(html, row['url']), metadata)
    doc = document(row, recipe, {'instructions_list':[s.action for s in recipe.instructions]})
    with closing(QdrantClient(':memory:')) as client:
        with patch('src.retrieval.qdrant.embed', side_effect=lambda texts: [[1.,0.,0.,0.] for t in texts]):
            index_docs(client, settings.INDIA_RECIPE_COLLECTION, [doc])
            before = client.retrieve(settings.INDIA_RECIPE_COLLECTION,[row['id']],with_vectors=True)[0].vector
            attach_extras(client,row,extras)
            tip_count = index_tips(client,extras)
        with patch('src.retrieval.qdrant.embed',side_effect=AssertionError('Metadata does not require embeddings')):
            attach_extras(client,row,extras)
            index_docs(client,settings.INDIA_RECIPE_COLLECTION,[doc],preserve_fields=('recipe_extras',))
            index_tips(client,extras)
        point = client.retrieve(settings.INDIA_RECIPE_COLLECTION,[row['id']],with_vectors=True)[0]
        assert np.allclose(point.vector,before) and point.payload['recipe_extras']['page_hash'] == metadata['page_hash']
        catalog = load_catalog(client)
        assert catalog.listings[row['id']].detail['extras']['recipe_id'] == row['id']
        with patch('src.retrieval.embeddings.embed_query',return_value=[1.,0.,0.,0.]):
            hits = search_recipe_extras(client,row['id'],'How should I store leftovers?')
        assert hits and all(h.payload['recipe_id'] == row['id'] for h in hits)
        with patch('src.retrieval.embeddings.embed_query',side_effect=AssertionError('Empty requested types need no query embedding')):
            assert search_recipe_extras(client,row['id'],'unused',extra_types=[]) == []
        assert client.count(settings.INDIA_TIPS_COLLECTION,exact=True).count == tip_count
        # Clearing this recipe's tips removes only that recipe's sidecar passages.
        empty = RecipeExtras(**extras.model_dump(exclude=set(EXTRA_FIELDS)))
        index_tips(client,empty)
        assert client.count(settings.INDIA_TIPS_COLLECTION,exact=True).count == 0
        assert client.count(settings.INDIA_RECIPE_COLLECTION,exact=True).count == 1


def test_optional_extras_failure_does_not_disable_cooking(source, tmp_path, monkeypatch):
    row, recipe, html, metadata = source
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    def prepared(current):
        cloned = recipe.model_copy(deep=True)
        cloned.metadata.source = current['url']
        cloned.metadata.revision_id = current['revision_id']
        return cloned, {'instructions_list':[s.action for s in cloned.instructions]}
    with closing(QdrantClient(':memory:')) as client:
        with patch.object(client,'close'), patch('src.ingestion.india.open_client',return_value=client), \
             patch('src.ingestion.india.prepare',side_effect=prepared), \
             patch('src.ingestion.extras.prepare_extras',side_effect=ValueError('Source card has changed')), \
             patch('src.retrieval.qdrant.embed',side_effect=lambda texts:[[1.,0.] for t in texts]):
            report = ingest(limit=2,extras=True)
        selected=[read_manifest()[0],read_manifest()[100]]
        for current in selected:
            status=report['recipes'][current['id']]
            assert status['indexed'] and status['extras']['status'] == 'failed'
            assert client.retrieve(settings.INDIA_RECIPE_COLLECTION,[current['id']])[0].payload['ready']
