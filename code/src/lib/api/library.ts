import { card, SessionError } from './client'
import type { Card, RecipeID } from './types'

type History = { session: string; slug: string; title: string; date: string; rating: number }
type Reference = { session_id: string; revision: number; recipe_id: RecipeID | null }
export type Library = { recipes: Card[]; history: History[]; sessions: Reference[] }
const object = (v: unknown): v is Record<string, unknown> =>
  v !== null && typeof v === 'object' && !Array.isArray(v)
function valid(v: unknown): v is Library {
  return (
    object(v) &&
    Array.isArray(v.recipes) &&
    v.recipes.every(card) &&
    Array.isArray(v.history) &&
    v.history.every(
      (h) =>
        object(h) &&
        typeof h.session === 'string' &&
        typeof h.slug === 'string' &&
        typeof h.title === 'string' &&
        typeof h.date === 'string' &&
        Number.isFinite(Date.parse(h.date)) &&
        typeof h.rating === 'number' &&
        h.rating >= 0 &&
        h.rating <= 5,
    ) &&
    Array.isArray(v.sessions) &&
    v.sessions.every(
      (s) =>
        object(s) &&
        typeof s.session_id === 'string' &&
        typeof s.revision === 'number' &&
        (s.recipe_id === null ||
          typeof s.recipe_id === 'string' ||
          typeof s.recipe_id === 'number'),
    )
  )
}
export async function readLibrary(): Promise<Library> {
  const response = await fetch('/api/cookmate/library', {
    cache: 'no-store',
    signal: AbortSignal.timeout(15000),
  })
  if (!response.ok)
    throw new SessionError(
      response.status,
      'Could not load your saved recipes and cooking history.',
    )
  const data: unknown = await response.json()
  if (!valid(data)) throw new SessionError(502, 'Could not verify your recipe library.')
  return data
}
