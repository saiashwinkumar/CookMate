import { SessionError, recipe as validRecipe, card as validCard } from './client'
import type { RecipeID, Recipe, RecipeExtras, SourceReference, Card } from './types'
export type ReferenceRecipe = {
  recipe_id?: RecipeID
  recipe_name: string | null
  ingredients: string[]
  instructions: string[]
  text: string | null
  source: string | null
  credit: string | null
  license: string | null
  procedure?: Recipe
  extras?: RecipeExtras
  similar_recipes?: (Card & { similarity: number })[]
}
const object = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
const text = (value: unknown) => value === null || typeof value === 'string'
const source = (value: unknown): value is SourceReference =>
  object(value) &&
  typeof value.url === 'string' &&
  typeof value.block_id === 'string' &&
  typeof value.quote === 'string'
const sources = (value: unknown) => Array.isArray(value) && value.length > 0 && value.every(source)
function validExtras(value: unknown): value is RecipeExtras {
  if (!object(value)) return false
  return (
    Array.isArray(value.step_images) &&
    value.step_images.every(
      (image) =>
        object(image) &&
        typeof image.image_url === 'string' &&
        text(image.caption) &&
        text(image.alt_text) &&
        sources(image.sources) &&
        (image.purpose === undefined || image.purpose === 'step' || image.purpose === 'finished'),
    ) &&
    ['pro_tips', 'serving_suggestions', 'storage_tips'].every(
      (field) =>
        Array.isArray(value[field]) &&
        value[field].every(
          (item: unknown) => object(item) && typeof item.text === 'string' && sources(item.sources),
        ),
    ) &&
    Array.isArray(value.faqs) &&
    value.faqs.every(
      (item) =>
        object(item) &&
        typeof item.question === 'string' &&
        typeof item.answer === 'string' &&
        sources(item.sources),
    ) &&
    ['complementary_dishes', 'alternative_dishes'].every(
      (field) =>
        Array.isArray(value[field]) &&
        value[field].every(
          (item: unknown) =>
            object(item) &&
            typeof item.title === 'string' &&
            typeof item.url === 'string' &&
            (item.catalog_recipe_id === null ||
              typeof item.catalog_recipe_id === 'string' ||
              (typeof item.catalog_recipe_id === 'number' &&
                Number.isSafeInteger(item.catalog_recipe_id))) &&
            sources(item.sources),
        ),
    )
  )
}
function valid(value: unknown): value is ReferenceRecipe {
  if (!value || typeof value !== 'object') return false
  const text = (v: unknown) => v === null || typeof v === 'string'
  return (
    (!('recipe_id' in value) ||
      typeof value.recipe_id === 'string' ||
      (typeof value.recipe_id === 'number' && Number.isSafeInteger(value.recipe_id))) &&
    'recipe_name' in value &&
    text(value.recipe_name) &&
    'ingredients' in value &&
    Array.isArray(value.ingredients) &&
    value.ingredients.every((v) => typeof v === 'string') &&
    'instructions' in value &&
    Array.isArray(value.instructions) &&
    value.instructions.every((v) => typeof v === 'string') &&
    'text' in value &&
    text(value.text) &&
    'source' in value &&
    text(value.source) &&
    'credit' in value &&
    text(value.credit) &&
    'license' in value &&
    text(value.license) &&
    (!('procedure' in value) || validRecipe(value.procedure)) &&
    (!('extras' in value) || validExtras(value.extras)) &&
    (!('similar_recipes' in value) ||
      (Array.isArray(value.similar_recipes) &&
        value.similar_recipes.every(
          (item) =>
            validCard(item) &&
            'similarity' in item &&
            typeof item.similarity === 'number' &&
            Number.isFinite(item.similarity),
        )))
  )
}
export async function readRecipe(id: RecipeID): Promise<ReferenceRecipe> {
  const response = await fetch('/api/cookmate/recipes?recipe_id=' + encodeURIComponent(id), {
    cache: 'no-store',
    signal: AbortSignal.timeout(15000),
  })
  if (!response.ok)
    throw new SessionError(response.status, 'Could not load this recipe. Please try again.')
  const data: unknown = await response.json()
  if (!valid(data)) throw new SessionError(502, 'Could not display this recipe.')
  return data
}
