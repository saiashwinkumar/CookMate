import type {
  Card,
  GraphResponse,
  Proposal,
  Recipe,
  RecipeID,
  RecipeSummary,
  Session,
} from './types'

export class SessionError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message)
  }
}
const object = (v: unknown): v is Record<string, unknown> =>
  v !== null && typeof v === 'object' && !Array.isArray(v)
const str = (v: unknown): v is string => typeof v === 'string'
const int = (v: unknown): v is number => typeof v === 'number' && Number.isSafeInteger(v)
const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)
const nil = <T>(v: unknown, check: (v: unknown) => v is T): v is T | null => v === null || check(v)
const array = <T>(v: unknown, check: (v: unknown) => v is T): v is T[] =>
  Array.isArray(v) && v.every(check)
const id = (v: unknown): v is RecipeID => str(v) || int(v)
const text = (v: unknown): v is string | null => nil(v, str)
const integer = (v: unknown): v is number | null => nil(v, int)
export const card = (v: unknown): v is Card =>
  object(v) &&
  id(v.recipe_id) &&
  text(v.recipe_name) &&
  array(v.ingredients, str) &&
  text(v.difficulty) &&
  text(v.cooking_time) &&
  text(v.cuisine) &&
  text(v.description) &&
  (v.cookable === undefined || typeof v.cookable === 'boolean') &&
  (v.image_url === undefined || text(v.image_url))
const summary = (v: unknown): v is RecipeSummary =>
  object(v) &&
  id(v.recipe_id) &&
  text(v.recipe_name) &&
  array(v.ingredients, str) &&
  text(v.difficulty) &&
  text(v.cooking_time) &&
  (v.servings === undefined || text(v.servings))
const ingredient = (v: unknown): v is Recipe['ingredients'][number] =>
  object(v) &&
  integer(v.ingredient_id) &&
  str(v.name) &&
  text(v.quantity) &&
  text(v.unit) &&
  text(v.preparation_state) &&
  nil(v.optionality, (x): x is boolean => typeof x === 'boolean')
const sourceInstruction = (v: unknown): v is NonNullable<Recipe['serving_guidance']>[number] =>
  object(v) && int(v.position) && v.position > 0 && str(v.quote)
const sourceReference = (
  v: unknown,
): v is NonNullable<Recipe['instructions'][number]['article_sources']>[number] =>
  object(v) &&
  str(v.url) &&
  str(v.block_id) &&
  str(v.quote) &&
  (v.heading === undefined || text(v.heading))
const instruction = (v: unknown): v is Recipe['instructions'][number] =>
  object(v) &&
  int(v.step_id) &&
  str(v.action) &&
  text(v.duration) &&
  array(v.dependencies, int) &&
  (v.title === undefined || str(v.title)) &&
  (v.monitoring_checks === undefined || array(v.monitoring_checks, str)) &&
  (v.conditional_corrections === undefined || array(v.conditional_corrections, str)) &&
  (v.tips === undefined || array(v.tips, str)) &&
  (v.equipment === undefined || array(v.equipment, str)) &&
  (v.source_instruction_refs === undefined ||
    array(v.source_instruction_refs, sourceInstruction)) &&
  (v.article_sources === undefined || array(v.article_sources, sourceReference)) &&
  (v.quantity_hint_ids === undefined || array(v.quantity_hint_ids, int))
const equipment = (v: unknown): v is Recipe['equipment'][number] =>
  object(v) &&
  str(v.name) &&
  (v.necessity === 'required' || v.necessity === 'optional' || v.necessity === 'unspecified')
const condition = (v: unknown): v is Recipe['cooking_conditions'][number] =>
  object(v) &&
  integer(v.step_id) &&
  text(v.temperature) &&
  text(v.flame_intensity) &&
  text(v.completion_indicator)
export const recipe = (v: unknown): v is Recipe =>
  object(v) &&
  object(v.recipe) &&
  text(v.recipe.name) &&
  text(v.recipe.description) &&
  text(v.recipe.cuisine) &&
  text(v.recipe.servings) &&
  text(v.recipe.difficulty) &&
  text(v.recipe.cooking_time) &&
  array(v.recipe.remarks, str) &&
  array(v.ingredients, ingredient) &&
  array(v.equipment, equipment) &&
  array(v.instructions, instruction) &&
  array(v.cooking_conditions, condition) &&
  (v.method_id === undefined || str(v.method_id)) &&
  (v.method_name === undefined || str(v.method_name)) &&
  (v.serving_guidance === undefined || array(v.serving_guidance, sourceInstruction)) &&
  (v.storage_guidance === undefined || array(v.storage_guidance, sourceInstruction))
const operation = (v: unknown): v is NonNullable<Proposal['operations']>[number] =>
  object(v) &&
  str(v.operation) &&
  (v.ingredient === undefined || text(v.ingredient)) &&
  (v.original === undefined || str(v.original)) &&
  (v.replacement === undefined || str(v.replacement))
const previewStep = (v: unknown): v is { step_id: number; action: string } =>
  object(v) && int(v.step_id) && str(v.action)
const preview = (v: unknown): v is NonNullable<Proposal['preview']> =>
  object(v) &&
  (v.recipe_name === undefined || text(v.recipe_name)) &&
  (v.ingredients === undefined || array(v.ingredients, str)) &&
  (v.cooking_time === undefined || text(v.cooking_time)) &&
  (v.instructions === undefined || array(v.instructions, previewStep))
const impact = (
  v: unknown,
): v is NonNullable<NonNullable<Proposal['adaptation']>['expected_impact']> =>
  object(v) &&
  str(v.taste) &&
  str(v.texture) &&
  str(v.cooking_time) &&
  (v.appearance === undefined || text(v.appearance))
const adaptation = (v: unknown): v is NonNullable<Proposal['adaptation']> =>
  object(v) && (v.expected_impact === undefined || nil(v.expected_impact, impact))
const proposal = (v: unknown): v is Proposal =>
  object(v) &&
  str(v.proposal_id) &&
  (v.summary === undefined || str(v.summary)) &&
  (v.instruction === undefined || str(v.instruction)) &&
  (v.reason === undefined || str(v.reason)) &&
  (v.notes === undefined || array(v.notes, str)) &&
  (v.alternatives === undefined || array(v.alternatives, str)) &&
  (v.operations === undefined || array(v.operations, operation)) &&
  (v.preview === undefined || preview(v.preview)) &&
  (v.sources === undefined || Array.isArray(v.sources)) &&
  (v.adaptation === undefined || adaptation(v.adaptation))
const responseTypes = new Set([
  'recipe_cards',
  'recipe_preview',
  'text',
  'multi_select',
  'numeric_input',
  'clarification',
  'modification_proposal',
  'ingredient_checklist',
  'preparation_overview',
  'cooking_tasks',
  'recovery_proposal',
  'completion',
  'error',
])
const response = (v: unknown): v is GraphResponse => {
  if (
    !object(v) ||
    !str(v.type) ||
    !responseTypes.has(v.type) ||
    !str(v.message) ||
    !array(v.available_actions, str) ||
    !object(v.data)
  )
    return false
  const d = v.data
  if (v.type === 'recipe_cards')
    return (
      (d.recipes === undefined || array(d.recipes, summary)) &&
      (d.mode === undefined || d.mode === 'browse')
    )
  if (v.type === 'modification_proposal' || v.type === 'recovery_proposal') return proposal(d)
  if (v.type === 'numeric_input')
    return (
      (d.field === undefined || str(d.field)) &&
      (d.min === undefined || int(d.min)) &&
      (d.serving_baseline === undefined || integer(d.serving_baseline))
    )
  if (v.type === 'multi_select')
    return (
      (d.options === undefined || array(d.options, str)) &&
      (d.ingredient_ids === undefined || array(d.ingredient_ids, int))
    )
  if (
    v.type === 'recipe_preview' ||
    v.type === 'ingredient_checklist' ||
    v.type === 'preparation_overview'
  )
    return (
      (d.recipe_id === undefined || id(d.recipe_id)) && (d.version === undefined || int(d.version))
    )
  if (v.type === 'cooking_tasks')
    return (
      (d.current_step === undefined || integer(d.current_step)) &&
      (d.active_steps === undefined || array(d.active_steps, int)) &&
      (d.available_steps === undefined || array(d.available_steps, int)) &&
      (d.completed_steps === undefined || array(d.completed_steps, int))
    )
  return (
    (d.sources === undefined || Array.isArray(d.sources)) &&
    (d.pending_question === undefined || str(d.pending_question)) &&
    (d.severity === undefined || d.severity === 'warning')
  )
}
const cooking = (v: unknown): v is NonNullable<Session['cooking']> => {
  if (
    !object(v) ||
    (v.status !== 'in_progress' && v.status !== 'paused' && v.status !== 'completed') ||
    !integer(v.current_step) ||
    !integer(v.suggested_timer_seconds) ||
    !array(v.completed_steps, int) ||
    !array(v.active_steps, int) ||
    !array(v.available_steps, int) ||
    !object(v.schedule) ||
    !Array.isArray(v.timers)
  )
    return false
  const s = v.schedule
  if (s.stage !== undefined && (!object(s.stage) || !str(s.stage.name))) return false
  if (
    s.primary !== undefined &&
    (!object(s.primary) ||
      !str(s.primary.action) ||
      !array(s.primary.details, str) ||
      !text(s.primary.tip) ||
      !array(s.primary.recovery, str))
  )
    return false
  if (
    s.parallel != null &&
    (!object(s.parallel) || !int(s.parallel.step_id) || !str(s.parallel.action))
  )
    return false
  if (
    v.glossary !== undefined &&
    (!Array.isArray(v.glossary) ||
      !v.glossary.every((term: unknown) => object(term) && str(term.term) && str(term.definition)))
  )
    return false
  if (v.suggested_questions !== undefined && !array(v.suggested_questions, str)) return false
  const assistance = v.step_assistance
  if (
    assistance !== undefined &&
    (!object(assistance) ||
      (assistance.portion_adjusted !== undefined &&
        typeof assistance.portion_adjusted !== 'boolean') ||
      (assistance.source_tips !== undefined && !array(assistance.source_tips, str)) ||
      (assistance.tips !== undefined &&
        (!Array.isArray(assistance.tips) ||
          !assistance.tips.every(
            (tip: unknown) => object(tip) && str(tip.text) && str(tip.source),
          ))) ||
      (assistance.images !== undefined &&
        (!Array.isArray(assistance.images) ||
          !assistance.images.every(
            (photo: unknown) =>
              object(photo) &&
              str(photo.url) &&
              text(photo.caption) &&
              text(photo.alt) &&
              str(photo.source),
          ))))
  )
    return false
  return v.timers.every(
    (t) =>
      object(t) &&
      str(t.timer_id) &&
      num(t.seconds) &&
      num(t.remaining) &&
      text(t.running_since) &&
      str(t.label),
  )
}
const message = (v: unknown): v is Session['conversation'][number] =>
  object(v) &&
  (v.role === 'assistant' || v.role === 'user') &&
  str(v.content) &&
  (v.sources === undefined || Array.isArray(v.sources))
const feedback = (v: unknown): v is NonNullable<Session['feedback']> =>
  object(v) &&
  int(v.rating) &&
  v.rating >= 1 &&
  v.rating <= 5 &&
  (v.comment === undefined || text(v.comment))

const ingredientGroups = (v: unknown): v is NonNullable<Session['ingredient_groups']> => {
  if (!object(v)) return false
  if (Object.keys(v).length === 0) return true // Discovery has no selected recipe.
  return ['essential', 'substitutable', 'optional'].every(
    (key) =>
      Array.isArray(v[key]) &&
      v[key].every(
        (row: unknown) => object(row) && integer(row.ingredient_id) && array(row.remarks, str),
      ),
  )
}

function isSession(v: unknown): v is Session {
  return (
    object(v) &&
    str(v.session_id) &&
    int(v.revision) &&
    v.revision > 0 &&
    [
      'discovery',
      'recipe_review',
      'ingredient_check',
      'time_check',
      'serving_selection',
      'final_review',
      'cooking',
      'completed',
      'ended',
    ].includes(String(v.phase)) &&
    nil(v.recipe_id, id) &&
    integer(v.version) &&
    integer(v.approved_version) &&
    response(v.response) &&
    array(v.recommendations, card) &&
    str(v.query) &&
    nil(v.recipe, recipe) &&
    object(v.modifications) &&
    integer(v.servings) &&
    typeof v.checklist_confirmed === 'boolean' &&
    text(v.pending_question) &&
    nil(v.pending_proposal, proposal) &&
    array(v.conversation, message) &&
    (v.recipe_faqs === undefined || (Array.isArray(v.recipe_faqs) && v.recipe_faqs.every(
      (faq: unknown) => object(faq) && str(faq.question) && str(faq.answer) && str(faq.category) &&
        ['overview', 'customization', 'cooking', 'completion'].includes(String(faq.display_phase)) &&
        typeof faq.inferred === 'boolean' && Array.isArray(faq.sources),
    ))) &&
    (v.ingredient_groups === undefined || ingredientGroups(v.ingredient_groups)) &&
    nil(v.feedback, feedback) &&
    (v.cooking_methods === undefined ||
      (Array.isArray(v.cooking_methods) &&
        v.cooking_methods.every(
          (method: unknown) => object(method) && str(method.id) && str(method.name),
        ))) &&
    nil(v.cooking, cooking)
  )
}
export function parseSession(v: unknown): Session {
  if (!isSession(v))
    throw new SessionError(
      502,
      'CookMate returned a response this app cannot display. Please try again.',
    )
  return v
}

export async function requestSession(path: string, init?: RequestInit): Promise<Session> {
  let result: Response
  try {
    result = await fetch('/api/cookmate/sessions' + path, {
      ...init,
      cache: 'no-store',
      signal: AbortSignal.timeout(310000),
    })
  } catch {
    throw new SessionError(503, 'Could not reach CookMate. Please try again.')
  }
  let data: unknown
  try {
    data = await result.json()
  } catch {
    throw new SessionError(502, 'CookMate returned an invalid response. Please try again.')
  }
  if (!result.ok) {
    throw new SessionError(
      result.status,
      object(data) && str(data.detail) ? data.detail : 'Could not reach CookMate.',
    )
  }
  return parseSession(data)
}
