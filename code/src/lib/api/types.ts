// Browser projection of src/api/projection.py and src/schemas/events.py.
export type RecipeID = string | number
export type Phase =
  | 'discovery'
  | 'recipe_review'
  | 'ingredient_check'
  | 'time_check'
  | 'serving_selection'
  | 'final_review'
  | 'cooking'
  | 'completed'
  | 'ended'
export type Card = {
  cookable?: boolean
  image_url?: string | null
  recipe_id: RecipeID
  recipe_name: string | null
  ingredients: string[]
  difficulty: string | null
  cooking_time: string | null
  cuisine: string | null
  description: string | null
}
export type RecipeSummary = Pick<
  Card,
  'recipe_id' | 'recipe_name' | 'ingredients' | 'difficulty' | 'cooking_time'
> & { servings?: string | null }
export type Ingredient = {
  ingredient_id: number | null
  name: string
  quantity: string | null
  unit: string | null
  preparation_state: string | null
  optionality: boolean | null
}
export type Instruction = {
  step_id: number
  action: string
  duration: string | null
  dependencies: number[]
  title?: string
  monitoring_checks?: string[]
  conditional_corrections?: string[]
  tips?: string[]
  equipment?: string[]
  source_instruction_refs?: SourceInstruction[]
  article_sources?: SourceReference[]
  quantity_hint_ids?: number[]
}
export type SourceInstruction = { position: number; quote: string }
export type SourceReference = {
  url: string
  block_id: string
  quote: string
  heading?: string | null
}
export type RecipeExtras = {
  faqs: { question: string; answer: string; sources: SourceReference[] }[]
  complementary_dishes: DishRecommendation[]
  alternative_dishes: DishRecommendation[]
  step_images: {
    image_url: string
    caption: string | null
    alt_text: string | null
    purpose?: 'step' | 'finished'
    sources: SourceReference[]
  }[]
  pro_tips: { text: string; sources: SourceReference[] }[]
  serving_suggestions: { text: string; sources: SourceReference[] }[]
  storage_tips: { text: string; sources: SourceReference[] }[]
}
export type DishRecommendation = {
  title: string
  url: string
  catalog_recipe_id: RecipeID | null
  sources: SourceReference[]
}
export type Recipe = {
  recipe: {
    name: string | null
    description: string | null
    cuisine: string | null
    servings: string | null
    difficulty: string | null
    cooking_time: string | null
    remarks: string[]
  }
  ingredients: Ingredient[]
  equipment: { name: string; necessity: 'required' | 'optional' | 'unspecified' }[]
  instructions: Instruction[]
  method_id?: string
  method_name?: string
  serving_guidance?: SourceInstruction[]
  storage_guidance?: SourceInstruction[]
  cooking_conditions: {
    step_id: number | null
    temperature: string | null
    flame_intensity: string | null
    completion_indicator: string | null
  }[]
}
export type Proposal = {
  proposal_id: string
  summary?: string
  instruction?: string
  reason?: string
  notes?: string[]
  alternatives?: string[]
  operations?: {
    operation: string
    ingredient?: string | null
    original?: string
    replacement?: string
  }[]
  preview?: {
    recipe_name?: string | null
    ingredients?: string[]
    cooking_time?: string | null
    instructions?: { step_id: number; action: string }[]
  }
  adaptation?: {
    expected_impact?: {
      taste: string
      texture: string
      cooking_time: string
      appearance?: string | null
    } | null
  }
  sources?: unknown[]
}
type Response<T extends string, D extends object> = {
  type: T
  message: string
  available_actions: string[]
  data: D
}
export type GraphResponse =
  | Response<'recipe_cards', { recipes?: RecipeSummary[]; mode?: 'browse' }>
  | Response<'recipe_preview', { recipe_id?: RecipeID; version?: number }>
  | Response<'numeric_input', { field?: string; min?: number; serving_baseline?: number | null }>
  | Response<'multi_select', { options?: string[]; ingredient_ids?: number[] }>
  | Response<'modification_proposal' | 'recovery_proposal', Proposal>
  | Response<
      'ingredient_checklist' | 'preparation_overview',
      { recipe_id?: RecipeID; version?: number }
    >
  | Response<
      'cooking_tasks',
      {
        current_step?: number | null
        active_steps?: number[]
        available_steps?: number[]
        completed_steps?: number[]
      }
    >
  | Response<
      'text' | 'clarification' | 'completion' | 'error',
      { sources?: unknown[]; pending_question?: string; severity?: 'warning' }
    >
export type Cooking = {
  status: 'in_progress' | 'paused' | 'completed'
  current_step: number | null
  suggested_timer_seconds: number | null
  completed_steps: number[]
  active_steps: number[]
  available_steps: number[]
  glossary?: { term: string; definition: string }[]
  suggested_questions?: string[]
  step_assistance?: {
    portion_adjusted?: boolean
    source_tips?: string[]
    tips?: { text: string; source: string }[]
    images?: { url: string; caption: string | null; alt: string | null; source: string }[]
  }
  schedule: {
    primary?: { action: string; details: string[]; tip: string | null; recovery: string[] }
    stage?: { name: string }
    parallel?: { step_id: number; action: string } | null
  }
  timers: {
    timer_id: string
    seconds: number
    remaining: number
    running_since: string | null
    label: string
  }[]
}
export type Session = {
  session_id: string
  revision: number
  phase: Phase
  recipe_id: RecipeID | null
  version: number | null
  approved_version: number | null
  response: GraphResponse
  recommendations: Card[]
  query: string
  recipe: Recipe | null
  modifications: Record<string, unknown>
  servings: number | null
  checklist_confirmed: boolean
  pending_question: string | null
  pending_proposal: Proposal | null
  conversation: { role: 'assistant' | 'user'; content: string; sources?: unknown[] }[]
  ingredient_groups?: Partial<
    Record<
      'essential' | 'substitutable' | 'optional',
      { ingredient_id: number | null; remarks: string[] }[]
    >
  >
  feedback: { rating: number; comment?: string | null } | null
  cooking: Cooking | null
  cooking_methods?: { id: string; name: string }[]
  recipe_faqs?: {
    question: string
    answer: string
    category: string
    display_phase: 'overview' | 'customization' | 'cooking' | 'completion'
    inferred: boolean
    sources: unknown[]
  }[]
}
