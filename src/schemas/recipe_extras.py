"""Publisher-authored recipe extras, separate from executable cooking recipes."""

from datetime import datetime
from typing import Literal
from urllib.parse import urldefrag
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator


TipCategory = Literal[
    'ingredients', 'preparation', 'technique', 'doneness', 'equipment',
    'troubleshooting', 'safety', 'general',
]


class ExtrasModel(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class SourceReference(ExtrasModel):
    url: HttpUrl
    block_id: str = Field(min_length=1)
    heading: str | None = None
    quote: str = Field(min_length=1)


class SourcedExtra(ExtrasModel):
    sources: list[SourceReference] = Field(min_length=1)


class DishRecommendation(SourcedExtra):
    title: str = Field(min_length=1)
    url: HttpUrl
    # An article link outside the manifest is a source reference, never a cookable card.
    catalog_recipe_id: UUID | None = None

    @model_validator(mode='after')
    def title_is_source_text(self):
        if not any(self.title.casefold() in ref.quote.casefold() for ref in self.sources):
            raise ValueError('Dish titles must appear in their source passage.')
        return self


class StepImage(SourcedExtra):
    purpose: Literal['step', 'finished'] = 'step'
    image_url: HttpUrl
    caption: str | None = None
    alt_text: str | None = None
    surrounding_text: list[str] = Field(default_factory=list)
    step_ids: list[int] = Field(default_factory=list)
    association: Literal['exact_text', 'text_overlap', 'unmatched'] = 'unmatched'

    @model_validator(mode='after')
    def check_association(self):
        if bool(self.step_ids) != (self.association != 'unmatched'):
            raise ValueError('Only text-supported image associations may have cooking step IDs.')
        if len(set(self.step_ids)) != len(self.step_ids) or any(s < 1 for s in self.step_ids):
            raise ValueError('Use unique positive cooking step IDs.')
        return self


class RecipeFAQ(SourcedExtra):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)

    @model_validator(mode='after')
    def question_answer_are_source_text(self):
        if self.question != self.sources[0].quote or self.answer != ' '.join(s.quote for s in self.sources[1:]):
            raise ValueError('FAQ questions and answers must be verbatim source passages.')
        return self


class RecipeAdvice(SourcedExtra):
    text: str = Field(min_length=1)

    @model_validator(mode='after')
    def advice_is_source_text(self):
        if self.text != ' '.join(ref.quote for ref in self.sources):
            raise ValueError('Advice must be verbatim source text.')
        return self


class RecipeTip(RecipeAdvice):
    category: TipCategory = 'general'


class RecipeExtras(ExtrasModel):
    recipe_id: UUID
    source_revision: str = Field(min_length=1)
    source_url: HttpUrl
    publisher: str
    author: str | None = None
    page_hash: str = Field(pattern=r'^[a-f0-9]{64}$')
    recipe_fingerprint: str = Field(pattern=r'^[a-f0-9]{64}$')
    fetched_at: datetime
    extracted_at: datetime
    extraction_version: str
    llm_status: Literal['not_requested', 'complete', 'partial'] = 'not_requested'
    llm_provider: str | None = None
    llm_model: str | None = None
    warnings: list[str] = Field(default_factory=list)
    complementary_dishes: list[DishRecommendation] = Field(default_factory=list)
    alternative_dishes: list[DishRecommendation] = Field(default_factory=list)
    step_images: list[StepImage] = Field(default_factory=list)
    faqs: list[RecipeFAQ] = Field(default_factory=list)
    pro_tips: list[RecipeTip] = Field(default_factory=list)
    serving_suggestions: list[RecipeAdvice] = Field(default_factory=list)
    storage_tips: list[RecipeAdvice] = Field(default_factory=list)

    @model_validator(mode='after')
    def validate_sources(self):
        page = urldefrag(str(self.source_url))[0]
        for field in EXTRA_FIELDS:
            for item in getattr(self, field):
                if any(urldefrag(str(ref.url))[0] != page for ref in item.sources):
                    raise ValueError('Every extra must cite this publisher page.')
        return self


EXTRA_FIELDS = (
    'complementary_dishes', 'alternative_dishes', 'step_images', 'faqs',
    'pro_tips', 'serving_suggestions', 'storage_tips',
)


class SelectedTip(ExtrasModel):
    block_id: str
    category: TipCategory = 'general'


class SelectedFAQ(ExtrasModel):
    question_block_id: str
    answer_block_ids: list[str] = Field(min_length=1)


class ExtrasSelection(ExtrasModel):
    """The model selects evidence IDs; it cannot manufacture prose, links or images."""

    complementary_links: list[str] = Field(default_factory=list)
    alternative_links: list[str] = Field(default_factory=list)
    pro_tips: list[SelectedTip] = Field(default_factory=list)
    serving_blocks: list[str] = Field(default_factory=list)
    storage_blocks: list[str] = Field(default_factory=list)
    faqs: list[SelectedFAQ] = Field(default_factory=list)
