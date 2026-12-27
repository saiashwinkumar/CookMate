import { SessionError } from './client'
import type { RecipeID } from './types'
export type ReferenceRecipe = {
  recipe_name: string | null
  ingredients: string[]
  instructions: string[]
  text: string | null
  source: string | null
  credit: string | null
  license: string | null
}
function valid(value: unknown): value is ReferenceRecipe {
  if (!value || typeof value !== 'object') return false
  const text = (v: unknown) => v === null || typeof v === 'string'
  return (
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
    text(value.license)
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
