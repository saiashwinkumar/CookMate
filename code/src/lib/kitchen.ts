export type Ingredient = { name: string; amount: number; unit: string; swap?: string | null; omit?: boolean | null }
export type Step = { title: string; instruction: string; cue: string; heat: string; minutes: number; waiting?: string | null }
export type Recipe = { slug: string; title: string; description: string; image: string; featured?: boolean | null; minutes: number; difficulty: string; cuisine: string; tags: string; equipment: string; ingredients: Ingredient[]; steps: Step[] }
export type Plan = { slug: string; title?: string; source?: {session_id: string; revision: number}; servings: number; changes: string[]; checks: string[]; step: number }
export type Kitchen = { profile: { experience: string; diet: string; allergies: string; cuisine: string; spice: string; equipment: string; units: string }; saved: Plan[]; history: { slug: string; date: string; rating: number; session?: string; title?: string }[]; active: Plan | null }
export const fresh: Kitchen = { profile: { experience: 'Beginner', diet: 'Anything', allergies: '', cuisine: 'Any cuisine', spice: 'Medium', equipment: '', units: 'Metric' }, saved: [], history: [], active: null }
const obj = (v: unknown): Record<string, unknown> => v && typeof v === 'object' && !Array.isArray(v) ? v as Record<string, unknown> : {}
const str = (v: unknown, max = 160) => typeof v === 'string' ? v.slice(0, max) : ''
const num = (v: unknown, min: number, max: number) => typeof v === 'number' && Number.isInteger(v) ? Math.max(min, Math.min(max, v)) : min
const arr = (v: unknown, max: number): unknown[] => Array.isArray(v) ? v.slice(0, max) : []
function cleanPlan(v: unknown): Plan {
  const p = obj(v)
  const src = obj(p.source)
  const source = typeof src.session_id === 'string' && /^[0-9a-f]{32}$/.test(src.session_id)
    && typeof src.revision === 'number' && Number.isSafeInteger(src.revision) && src.revision > 0
    ? {session_id: src.session_id, revision: src.revision} : undefined
  return { slug: str(p.slug, 100), title: str(p.title), source, servings: num(p.servings, 1, 12), step: num(p.step, 0, 60), changes: arr(p.changes, 30).map(v => str(v)), checks: arr(p.checks, 60).map(v => str(v)) }
}
export function cleanKitchen(v: unknown): Kitchen {
  const k = obj(v), p = obj(k.profile)
  const profile = { ...fresh.profile }
  for (const key of Object.keys(profile) as (keyof typeof profile)[]) if (typeof p[key] === 'string') profile[key] = str(p[key])
  return { profile, saved: arr(k.saved, 60).map(cleanPlan).filter(p => p.slug),
    history: arr(k.history, 100).map(v => { const h = obj(v); return { slug: str(h.slug, 100), date: str(h.date, 30), session: str(h.session, 32), title: str(h.title), rating: num(h.rating, 0, 5) } }).filter(h => h.slug && Number.isFinite(Date.parse(h.date))),
    active: k.active ? cleanPlan(k.active) : null }
}
