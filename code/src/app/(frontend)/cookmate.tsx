'use client'

import Image from 'next/image'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { cleanKitchen, fresh, type Kitchen, type Plan } from '@/lib/kitchen'
import { sendEvent, type Card, type RecipeID, type Session } from '@/lib/cooking-session'
import type { Cooking, Recipe, RecipeExtras, DishRecommendation } from '@/lib/api/types'
import { overviewPlan } from '@/lib/recipe-overview'
import { useCookMateSession } from '@/hooks/useCookMateSession'
import { readLibrary, type Library } from '@/lib/api/library'
import { readRecipe, type ReferenceRecipe } from '@/lib/api/recipes'

const glyphs: Record<string, ReactNode> = {
  chef: (
    <>
      <path d="M6 15a4 4 0 0 1 1-7.8A5 5 0 0 1 17 7a4 4 0 0 1 1 8v5H6z" />
      <path d="M6 17h12" />
    </>
  ),
  home: (
    <>
      <path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z" />
      <path d="M9 21v-7h6v7" />
    </>
  ),
  book: (
    <>
      <rect x="5" y="3" width="15" height="18" rx="2" />
      <path d="M9 3v18m3-13h5m-5 4h5" />
    </>
  ),
  heart: (
    <path d="M20.8 5.8a5 5 0 0 0-7.1 0L12 7.5l-1.7-1.7a5 5 0 0 0-7.1 7.1l1.7 1.7L12 21l7.1-6.4 1.7-1.7a5 5 0 0 0 0-7.1Z" />
  ),
  history: (
    <>
      <path d="M3.2 11a9 9 0 1 1 2.1 7M3 5v6h6m3-4v5l3 2" />
    </>
  ),
  user: (
    <>
      <circle cx="12" cy="8" r="3.5" />
      <path d="M5 21v-2a7 7 0 0 1 14 0v2" />
    </>
  ),
  spark: (
    <>
      <path d="m12 2 2.6 7.4L22 12l-7.4 2.6L12 22l-2.6-7.4L2 12l7.4-2.6z" />
      <path d="M20 2v4m-2-2h4" />
    </>
  ),
  arrow: <path d="M4 12h15m-6-6 6 6-6 6" />,
  chevron: <path d="m9 18 6-6-6-6" />,
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  level: <path d="M5 20v-5m7 5v-9m7 9V5" />,
  chat: <path d="M21 11a9 9 0 0 1-9 9 11 11 0 0 1-4-.8l-5 1.5 1.5-5A9 9 0 1 1 21 11Z" />,
  leaf: (
    <>
      <path d="M20 4c0 11-5 16-11 15-4-.6-6-4-4-8 2-5 8-4 15-7Z" />
      <path d="M4 21c3-5 6-8 11-11" />
    </>
  ),
  bolt: <path d="m13 2-9 12h7l-1 8 10-12h-7z" />,
  close: <path d="m6 6 12 12M18 6 6 18" />,
  check: <path d="m5 12 4 4L19 6" />,
}
function Icon({ name, size = 19 }: { name: string; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.65"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      className="shrink-0"
    >
      {glyphs[name]}
    </svg>
  )
}
const primary =
  'inline-flex min-h-11 items-center justify-center gap-2 rounded-xl bg-pine px-5 py-2.5 text-sm font-bold text-white hover:bg-[#285642] disabled:opacity-60'
const secondary =
  'inline-flex min-h-11 items-center justify-center gap-2 rounded-xl border border-line bg-white px-4 py-2 text-sm font-bold hover:bg-moss disabled:opacity-60'
const field = 'min-h-11 w-full rounded-xl border border-line bg-white px-3 py-2 text-sm'
const panel = 'rounded-2xl border border-line bg-white p-5 sm:p-7'
const eyebrow = 'text-xs font-bold tracking-[.17em] uppercase'
const nav = [
  ['home', 'Discover', 'home'],
  ['browse', 'Browse recipes', 'book'],
  ['saved', 'Saved recipes', 'heart'],
  ['history', 'Cooking history', 'history'],
  ['profile', 'My profile', 'user'],
] as const
const filters = [
  ['All recipes', ''],
  ['Quick & easy', 'bolt'],
  ['Vegetarian', 'leaf'],
  ['Comfort food', 'heart'],
] as const
type View = (typeof nav)[number][0] | 'detail' | 'custom' | 'prep' | 'cook' | 'done'
type DisplayCard = {
  id: RecipeID
  slug: string
  title: string
  description: string
  image: string
  time: string | null
  difficulty: string | null
  cuisine: string | null
}
const filtersQuery: Record<string, string> = {
  'Quick & easy': 'easy recipes in 25 minutes or less',
  Vegetarian: 'vegetarian recipes',
  'Comfort food': 'comfort food',
}
const recipeKey = (id: RecipeID) => JSON.stringify(id)
type PhotoCandidate = { title: string; ingredients: string[]; image: string }
const normalize = (value: string) =>
  value
    .trim()
    .toLocaleLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
function matchingPhoto(card: Card, photos: PhotoCandidate[]): string {
  const ingredients = new Set(card.ingredients.map(normalize))
  const matches = photos.filter(
    (photo) =>
      photo.title.trim().toLocaleLowerCase() ===
        (card.recipe_name ?? '').trim().toLocaleLowerCase() &&
      photo.ingredients.filter((name) => ingredients.has(normalize(name))).length >=
        Math.min(2, ingredients.size),
  )
  return matches.length === 1 ? matches[0].image : ''
}
function parseRecipeID(value: string): RecipeID | null {
  try {
    const id: unknown = JSON.parse(value)
    return typeof id === 'string' || (typeof id === 'number' && Number.isSafeInteger(id))
      ? id
      : null
  } catch {
    return null
  }
}
function SourceDetails({ sources }: { sources?: unknown[] }) {
  if (!sources?.length) return null
  return (
    <details className="mt-3 text-xs text-muted">
      <summary className="cursor-pointer py-2 font-bold">Sources</summary>
      <ul className="space-y-1 pl-4">
        {sources.map((source, index) => {
          const title =
            source &&
            typeof source === 'object' &&
            'title' in source &&
            typeof source.title === 'string'
              ? source.title
              : null
          const credit =
            source &&
            typeof source === 'object' &&
            'source' in source &&
            typeof source.source === 'string'
              ? source.source
              : null
          return (
            <li key={index}>
              {title ?? credit ?? `Source ${index + 1}`}
              {title && credit ? ` · ${credit}` : ''}
            </li>
          )
        })}
      </ul>
    </details>
  )
}

function FaqList({ entries }: { entries: { question: string; answer: string; inferred?: boolean; sources?: unknown[] }[] }) {
  return (
    <div className="divide-y divide-line">
      {entries.map((faq) => (
        <details key={faq.question} className="py-3">
          <summary className="cursor-pointer font-bold">{faq.question}</summary>
          {faq.inferred && <p className="mt-2 text-xs text-muted">Suggested approach</p>}
          <p className="mt-2 whitespace-pre-wrap text-sm leading-relaxed">{faq.answer}</p>
          <SourceDetails sources={faq.sources} />
        </details>
      ))}
    </div>
  )
}

function sessionView(session: Session): View {
  switch (session.phase) {
    case 'discovery':
      return session.query ||
        (session.response.type === 'recipe_cards' && session.response.data.mode === 'browse')
        ? 'browse'
        : 'home'
    case 'cooking':
      return 'cook'
    case 'completed':
      return 'done'
    case 'ended':
      return session.cooking?.status === 'completed' ? 'done' : 'home'
    case 'serving_selection':
    case 'final_review':
      return 'prep'
    case 'ingredient_check':
    case 'time_check':
      return 'custom'
    default:
      return session.pending_proposal ||
        session.pending_question ||
        session.response.type === 'recipe_cards'
        ? 'custom'
        : 'detail'
  }
}

type StepPhoto = NonNullable<NonNullable<Cooking['step_assistance']>['images']>[number]

function StepPhotograph({ photo }: { photo: StepPhoto }) {
  const [failed, setFailed] = useState(false)
  return (
    <figure>
      <div className="relative aspect-[4/3] overflow-hidden rounded-xl bg-moss">
        {failed ? (
          <div className="grid h-full place-content-center gap-2 p-4 text-center text-sm">
            <p>This publisher photo could not be loaded.</p>
            <a
              className="font-bold text-pine underline"
              href={photo.url}
              target="_blank"
              rel="noreferrer"
            >
              Open original photo
            </a>
          </div>
        ) : (
          <Image
            src={photo.url}
            alt={photo.alt ?? photo.caption ?? 'Publisher step photograph'}
            fill
            unoptimized
            onError={() => setFailed(true)}
            className="object-contain"
          />
        )}
      </div>
      <figcaption className="mt-1 text-sm text-muted">
        {photo.caption}{' '}
        <a className="underline" href={photo.source} target="_blank" rel="noreferrer">
          Publisher photo
        </a>
      </figcaption>
    </figure>
  )
}

function RecipeGuidance({
  recipe,
  extras,
  prominent = false,
}: {
  recipe: Recipe
  extras?: RecipeExtras
  prominent?: boolean
}) {
  const unique = (texts: string[]) => [
    ...new Map(
      texts.map((text) => [text.toLowerCase().replace(/\s+/g, ' ').trim(), text]),
    ).values(),
  ]
  const storage = unique(
    extras?.storage_tips.length
      ? extras.storage_tips.map((item) => item.text)
      : (recipe.storage_guidance ?? []).map((item) => item.quote),
  )
  const stored = new Set(storage.map((text) => text.toLowerCase().replace(/\s+/g, ' ').trim()))
  const serving = unique(
    extras?.serving_suggestions.length
      ? extras.serving_suggestions.map((item) => item.text)
      : (recipe.serving_guidance ?? []).map((item) => item.quote),
  ).filter((text) => !stored.has(text.toLowerCase().replace(/\s+/g, ' ').trim()))
  return (
    <div className="space-y-4 text-sm">
      {(
        [
          ['Serving suggestions', serving],
          ['Storage and leftovers', storage],
        ] as const
      ).map(
        ([title, items]) =>
          !!items?.length && (
            <section
              key={title}
              aria-label={title}
              className={`rounded-xl bg-moss ${prominent ? 'border-2 border-pine/20 p-5' : 'p-4'}`}
            >
              <h2 className={prominent ? 'font-display text-2xl font-bold' : 'font-bold'}>
                {title}
              </h2>
              <ul className="mt-2 space-y-2">
                {items.map((text) => (
                  <li key={text}>{text}</li>
                ))}
              </ul>
            </section>
          ),
      )}
    </div>
  )
}

function DishLinks({
  dishes,
  recipes,
  onOpen,
  busy,
}: {
  dishes: DishRecommendation[]
  recipes: Card[]
  onOpen: (id: RecipeID) => void
  busy: boolean
}) {
  return (
    <ul className="flex flex-wrap gap-2 text-sm">
      {dishes.map((dish) => {
        const target = recipes.find(
          (recipe) => recipe.recipe_id === dish.catalog_recipe_id && recipe.cookable !== false,
        )
        return (
          <li key={dish.url} className="rounded-full bg-moss px-3 py-2">
            {target ? (
              <a
                className="font-bold text-pine underline underline-offset-4"
                href={`/?recipe=${encodeURIComponent(target.recipe_id)}`}
                aria-disabled={busy}
                onClick={(event) => {
                  if (busy) {
                    event.preventDefault()
                    return
                  }
                  if (
                    event.button === 0 &&
                    !event.metaKey &&
                    !event.ctrlKey &&
                    !event.shiftKey &&
                    !event.altKey
                  ) {
                    event.preventDefault()
                    onOpen(target.recipe_id)
                  }
                }}
              >
                {dish.title}
              </a>
            ) : (
              <span>{dish.title}</span>
            )}
          </li>
        )
      })}
    </ul>
  )
}

function PublisherExtras({ recipe }: { recipe: ReferenceRecipe }) {
  const extras = recipe.extras
  if (!extras) return null
  return (
    <section className={`${panel} space-y-4`} aria-label="Publisher photos and advice">
      <p className="text-sm text-muted">
        From the publisher’s original recipe. Photographs show the original ingredients and method.
      </p>
      {!!extras.step_images.length && (
        <details>
          <summary className="cursor-pointer py-2 font-bold">
            All publisher photos ({extras.step_images.length})
          </summary>
          <div className="mt-3 grid gap-4 sm:grid-cols-2">
            {extras.step_images.map((image) => (
              <StepPhotograph
                key={image.image_url}
                photo={{
                  url: image.image_url,
                  caption: image.caption,
                  alt: image.alt_text,
                  source: image.sources[0].url,
                }}
              />
            ))}
          </div>
        </details>
      )}
      {!!extras.pro_tips.length && (
        <details>
          <summary className="cursor-pointer py-2 font-bold">
            All expert tips ({extras.pro_tips.length})
          </summary>
          <ul className="mt-3 space-y-3 text-sm">
            {extras.pro_tips.map((tip) => (
              <li key={tip.text}>
                {tip.text}{' '}
                <a
                  className="font-bold text-pine underline"
                  href={tip.sources[0].url}
                  target="_blank"
                  rel="noreferrer"
                >
                  Source
                </a>
              </li>
            ))}
          </ul>
        </details>
      )}
    </section>
  )
}

function Photo({ r, hero = false }: { r: DisplayCard; hero?: boolean }) {
  const [failed, setFailed] = useState(false)
  return r.image && !failed ? (
    <Image
      src={r.image}
      alt={r.title}
      fill
      unoptimized={/^https?:\/\//.test(r.image)}
      sizes={hero ? '(max-width: 768px) 100vw, 56vw' : '(max-width: 640px) 100vw, 33vw'}
      className={`object-cover ${hero ? 'object-[center_52%]' : 'object-center'}`}
      onError={() => setFailed(true)}
      preload={hero}
    />
  ) : (
    <div className="absolute inset-0 grid place-items-center bg-[#304b36] text-[#e9e7ca]">
      <Icon name="chef" size={54} />
      <span className="sr-only">Photo unavailable</span>
    </div>
  )
}
function Meta({ r }: { r: DisplayCard }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-sm font-medium">
      {r.time && (
        <span className="flex items-center gap-1.5">
          <Icon name="clock" size={16} />
          {r.time}
        </span>
      )}
      {r.difficulty && (
        <span className="flex items-center gap-1.5">
          <Icon name="level" size={16} />
          {r.difficulty}
        </span>
      )}
    </div>
  )
}
function Modal({
  title,
  children,
  close,
}: {
  title: string
  children: ReactNode
  close: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    d?.showModal()
    return () => {
      d?.close()
    }
  }, [])
  return (
    <dialog
      ref={ref}
      aria-labelledby="modal-title"
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      className="m-auto max-h-[85dvh] w-[min(92vw,540px)] overflow-auto rounded-2xl bg-paper p-6 text-ink shadow-xl backdrop:bg-[#152b23]/55"
    >
      <div className="mb-5 flex items-center justify-between gap-3">
        <h2 id="modal-title" className="font-display text-2xl font-bold">
          {title}
        </h2>
        <button className={secondary} onClick={close} aria-label="Close dialog">
          <Icon name="close" />
        </button>
      </div>
      {children}
    </dialog>
  )
}
export default function CookMate({ photos }: { photos: PhotoCandidate[] }) {
  const [savedVersions, setSavedVersions] = useState<Record<string, RecipeID>>({})
  const [preparing, setPreparing] = useState(false)
  const [sourceID, setSourceID] = useState<RecipeID | null>(null)
  const [reference, setReference] = useState<ReferenceRecipe | null>(null)
  const [article, setArticle] = useState<ReferenceRecipe | null>(null)
  const [visible, setVisible] = useState(24)
  const [library, setLibrary] = useState<Library | null>(null)
  const [view, setView] = useState<View>('home')
  const [kitchen, setKitchen] = useState(fresh)
  const [email, setEmail] = useState<string | null>(null)
  const [error, setError] = useState('')
  const [account, setAccount] = useState(false)
  const [signup, setSignup] = useState(false)
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState('All recipes')
  const [message, setMessage] = useState('')
  const [feedbackComment, setFeedbackComment] = useState('')
  const [number, setNumber] = useState('')
  const [editingServings, setEditingServings] = useState(false)
  const [outline, setOutline] = useState(false)
  const [chatPending, setChatPending] = useState(false)
  const [cancelingChat, setCancelingChat] = useState(false)
  const [chatFailure, setChatFailure] = useState('')
  const cancelChat = useRef(false)
  const [setup, setSetup] = useState(false)
  const {
    session,
    ready,
    busy,
    notice,
    setNotice,
    publish: syncSession,
    run,
    submit,
    read: readSession,
    create: createSession,
  } = useCookMateSession(email)
  const headline = useRef<HTMLHeadingElement>(null)
  const chatLog = useRef<HTMLDivElement>(null)
  const migratedSession = useRef<string | null>(null)
  const linkedRecipeRead = useRef(false)
  const sync = useRef<Promise<unknown>>(Promise.resolve())
  const profile = kitchen.profile
  const pointer = 'cookmate-session:' + (email ?? '')
  const cooking = session?.cooking
  const data = session?.recipe
  const currentArticle = article?.recipe_id === session?.recipe_id ? article : null
  const reviewedFaqs = session?.recipe_faqs ?? []
  const publisherFaqs = currentArticle?.extras?.faqs ?? []
  const overviewFaqs = [
    ...reviewedFaqs,
    ...publisherFaqs.filter((faq) => !reviewedFaqs.some((entry) => entry.question === faq.question))
      .map((faq) => ({ ...faq, sources: faq.sources.map((source) => ({ title: source.heading, source: source.url })) })),
  ]
  const customizationQuestions = reviewedFaqs.filter((faq) => faq.display_phase === 'customization')
  const completionFaqs = reviewedFaqs.filter((faq) => faq.display_phase === 'completion')
  const info = data?.recipe
  const actions = session?.response.available_actions ?? []
  const can = (event: string) => !busy && actions.includes(event)
  const proposal = session?.pending_proposal
  const servings = session?.servings ?? info?.servings
  const step = data?.instructions.find((step) => step.step_id === cooking?.current_step)
  const condition = data?.cooking_conditions.find((row) => row.step_id === step?.step_id)
  const stepTips = [
    ...(cooking?.step_assistance?.tips ?? []),
    ...(cooking?.step_assistance?.source_tips ?? []).map((text) => ({ text, source: null })),
  ]
    .filter((tip, i, all) => all.findIndex((item) => item.text === tip.text) === i)
    .slice(0, 2)
  const phase = session?.phase
  const search = session?.query ?? ''
  const paused = cooking?.status === 'paused'
  const ref = { recipe_id: session?.recipe_id, version: session?.version }

  useEffect(() => {
    let live = true
    setArticle(null)
    if (session?.recipe_id !== null && session?.recipe_id !== undefined) {
      void readRecipe(session.recipe_id)
        .then((value) => {
          if (live) setArticle(value)
        })
        .catch(() => {})
    }
    return () => {
      live = false
    }
  }, [session?.recipe_id])

  useEffect(() => {
    let local = fresh
    try {
      local = cleanKitchen(JSON.parse(localStorage.getItem('cookmate-guest') ?? 'null'))
    } catch {}
    async function restore() {
      let identity = ''
      let loadedKitchen = local
      try {
        const result = await fetch('/kitchen-sync')
        if (result.ok) {
          const data = await result.json()
          identity = data.email ?? ''
          if (identity) loadedKitchen = cleanKitchen(data.kitchen)
        }
      } catch {}
      setEmail(identity)
      setKitchen(loadedKitchen)
    }
    void restore()
  }, [])

  const firstSession = useRef(true)
  useEffect(() => {
    if (!session || !firstSession.current) return
    firstSession.current = false
    setQuery(session.query)
    setView(sessionView(session))
  }, [session])

  useEffect(() => {
    if (session && ['detail', 'custom', 'prep', 'cook', 'done'].includes(view)) {
      setView((previous) =>
        previous === 'custom' && session.phase === 'recipe_review'
          ? previous
          : sessionView(session),
      )
    }
    setEditingServings(false)
  }, [session?.phase, session?.version])

  useEffect(() => {
    if (!ready) return
    if (!email) {
      try {
        localStorage.setItem('cookmate-guest', JSON.stringify(kitchen))
      } catch {}
      return
    }
    const body = JSON.stringify({ action: 'save', kitchen })
    sync.current = sync.current
      .catch(() => {})
      .then(async () => {
        const result = await fetch('/kitchen-sync', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body,
        })
        if (!result.ok) throw new Error()
      })
      .catch(() => {
        setNotice('Could not sync your kitchen. Changes are still in this tab.')
      })
  }, [kitchen, email, ready])

  useEffect(() => {
    if (!ready || !session) return
    let live = true
    void readLibrary()
      .then((value) => {
        if (live) setLibrary(value)
      })
      .catch(() => {
        if (live) setNotice('Could not verify saved recipes and cooking history. Please try again.')
      })
    return () => {
      live = false
    }
  }, [ready, session, view])

  useEffect(() => {
    if (!ready || view !== 'saved') return
    let live = true
    const sources = kitchen.saved.flatMap((plan) =>
      plan.source ? [{ ...plan.source, slug: plan.slug }] : [],
    )
    void Promise.all(
      sources.map(async (source) => {
        try {
          const snapshot = await readSession(source.session_id, source.revision)
          return snapshot.recipe_id === parseRecipeID(source.slug)
            ? { key: source.session_id + ':' + source.revision, id: snapshot.recipe_id }
            : null
        } catch {
          return null
        }
      }),
    ).then((rows) => {
      if (live)
        setSavedVersions(
          Object.fromEntries(
            rows.flatMap((row) => (row && row.id !== null ? [[row.key, row.id]] : [])),
          ),
        )
    })
    return () => {
      live = false
    }
  }, [ready, view, kitchen.saved])

  useEffect(() => {
    if (!library || !session || !ready || busy || migratedSession.current === session.session_id)
      return
    const allowed = new Set(library.recipes.map((recipe) => recipe.recipe_id))
    const obsolete =
      (session.recipe_id !== null && !allowed.has(session.recipe_id)) ||
      session.recommendations.some((recipe) => !allowed.has(recipe.recipe_id))
    if (!obsolete) return
    migratedSession.current = session.session_id
    void run(async () => {
      setReference(null)
      setSourceID(null)
      publish(await createSession(crypto.randomUUID()), 'home')
      setNotice(
        'The recipe catalog has been updated. Choose a recipe from the new Indian collection.',
      )
    })
  }, [library, session, ready, busy])

  useEffect(() => {
    if (chatLog.current) chatLog.current.scrollTop = chatLog.current.scrollHeight
  }, [session?.conversation, view])

  function go(to: View) {
    setView(to)
    window.scrollTo(0, 0)
    requestAnimationFrame(() => headline.current?.focus({ preventScroll: true }))
  }

  function publish(next: Session, to?: View) {
    syncSession(next)
    if (next.session_id !== session?.session_id) {
      setMessage('')
      setChatFailure('')
      setOutline(false)
    }
    if (next.phase !== phase || next.version !== session?.version) {
      setNumber('')
    }
    if (
      next.cooking?.status === 'completed' &&
      localStorage.getItem(pointer + ':resume') === next.session_id
    )
      localStorage.removeItem(pointer + ':resume')
    const target = to ?? sessionView(next)
    if (target !== view) go(target)
    else if (view === 'custom' && next.phase === 'recipe_review' && !to) go(target)
  }

  function event(name: string, payload: Record<string, unknown> = {}, to?: View) {
    return run(async () => {
      if (!session) return
      const next = await submit(name, payload)
      publish(next, next.response.type === 'error' ? view : to)
      if (next.response.type === 'error') setNotice(next.response.message)
      if (name === 'set_servings' && next.response.type !== 'error') setEditingServings(false)
      if (name === 'user_message' && next.response.type !== 'error') setMessage('')
    })
  }

  async function discovery(name: string, payload: Record<string, unknown>, to: View) {
    await run(async () => {
      if (!session) await fetch('/api/cookmate/health')
      const base =
        session?.phase === 'discovery' ? session : await createSession(crypto.randomUUID())
      if (
        session &&
        [
          'cooking',
          'recipe_review',
          'ingredient_check',
          'time_check',
          'serving_selection',
          'final_review',
        ].includes(session.phase)
      )
        localStorage.setItem(pointer + ':resume', session.session_id)
      const next = await sendEvent(base, name, payload)
      publish(next, next.response.type === 'error' ? sessionView(next) : to)
      if (next.response.type === 'error') setNotice(next.response.message)
    })
  }

  function navigate(to: View) {
    if (to === 'home' || to === 'browse') {
      setQuery('')
      setFilter('All recipes')
      setVisible(24)
      void discovery(to === 'home' ? 'load_home' : 'browse_recipes', {}, to)
    } else go(to)
  }

  function open(id: RecipeID) {
    setSourceID(id)
    setPreparing(true)
    const work =
      phase === 'recipe_review' && view === 'custom'
        ? event('select_recipe', { recipe_id: id })
        : discovery('select_recipe', { recipe_id: id }, 'detail')
    void work.finally(() => setPreparing(false))
  }

  useEffect(() => {
    if (!ready || busy || !library || !session || linkedRecipeRead.current) return
    linkedRecipeRead.current = true
    const url = new URL(window.location.href)
    const requested = url.searchParams.get('recipe')
    if (!requested) return
    url.searchParams.delete('recipe')
    window.history.replaceState(window.history.state, '', url.pathname + url.search + url.hash)
    const target = library.recipes.find(
      (recipe) => String(recipe.recipe_id) === requested && recipe.cookable !== false,
    )
    if (target) open(target.recipe_id)
    else setNotice('That recipe is not available in the current catalog.')
  }, [ready, busy, library, session?.session_id])

  function resume() {
    void run(async () => {
      const id = localStorage.getItem(pointer + ':resume')
      if (id) publish(await readSession(id))
    })
  }

  function display(card: Card): DisplayCard {
    const title = card.recipe_name ?? 'Recipe'
    return {
      id: card.recipe_id,
      slug: recipeKey(card.recipe_id),
      title,
      time: card.cooking_time,
      difficulty: card.difficulty,
      cuisine: card.cuisine,
      description: card.description ?? '',
      image: card.image_url ?? matchingPhoto(card, photos),
    }
  }
  const r =
    info &&
    session?.recipe_id != null &&
    (!library || library.recipes.some((recipe) => recipe.recipe_id === session.recipe_id))
      ? display({
          recipe_id: session.recipe_id,
          recipe_name: info.name,
          image_url:
            library?.recipes.find((recipe) => recipe.recipe_id === session.recipe_id)?.image_url ??
            session.recommendations.find((recipe) => recipe.recipe_id === session.recipe_id)
              ?.image_url,
          cuisine: info.cuisine,
          difficulty: info.difficulty,
          description: info.description,
          cooking_time: info.cooking_time,
          ingredients: data?.ingredients.map((item) => item.name) ?? [],
        })
      : null
  const recommendations = (session?.recommendations ?? [])
    .filter(
      (recipe) => !library || library.recipes.some((row) => row.recipe_id === recipe.recipe_id),
    )
    .map(display)
  const top = view === 'home' ? recommendations[0] : undefined
  const cards = top ? recommendations.slice(1) : recommendations.slice(0, visible)
  const verifiedSaved = kitchen.saved.filter((plan) => {
    const id = parseRecipeID(plan.slug)
    if (id === null || !library?.recipes.some((recipe) => recipe.recipe_id === id)) return false
    return !plan.source || savedVersions[plan.source.session_id + ':' + plan.source.revision] === id
  })
  const history = library?.history ?? []
  const sealed = !!r && kitchen.saved.some((plan) => plan.slug === r.slug)

  function save(card: DisplayCard, source?: Plan['source']) {
    setKitchen((k) => {
      const found = k.saved.some((p) => p.slug === card.slug)
      const rest = k.saved.filter((p) => p.slug !== card.slug)
      if (found && !source) return { ...k, saved: rest }
      const entry: Plan = {
        slug: card.slug,
        title: card.title,
        source,
        servings: 1,
        changes: [],
        checks: [],
        step: 0,
      }
      return { ...k, saved: [entry, ...rest].slice(0, 60) }
    })
  }

  function openSaved(entry: Plan) {
    if (entry.source) {
      const source = entry.source
      void run(async () => {
        if (session?.phase === 'cooking')
          localStorage.setItem(pointer + ':resume', session.session_id)
        publish(await createSession(crypto.randomUUID(), source))
      })
    } else {
      const id = parseRecipeID(entry.slug)
      if (id !== null) open(id)
      else
        setNotice(
          'This saved recipe uses an older catalog ID. Find the recipe in Browse to save it again.',
        )
    }
  }

  function cookAgain(slug: string) {
    const id = parseRecipeID(slug)
    if (id !== null) open(id)
    else setNotice('This recipe uses an older catalog ID. Find it in Browse to cook it again.')
  }

  const card = (r: DisplayCard, savedPlan?: Plan) => {
    const saved = kitchen.saved.some((p) => p.slug === r.slug)
    return (
      <article
        key={r.slug}
        className="group relative overflow-hidden rounded-[18px] border border-line bg-[#fffefa] transition-shadow hover:shadow-md"
      >
        <button
          disabled={busy}
          className="block w-full text-left"
          onClick={() => (savedPlan ? openSaved(savedPlan) : open(r.id))}
        >
          <div className="relative h-39 overflow-hidden sm:h-41 lg:h-43">
            <Photo key={r.image} r={r} />
          </div>
          <div className="space-y-2 p-4">
            {r.cuisine && (
              <span className="rounded-full bg-moss px-2.5 py-1 text-xs font-bold text-pine">
                {r.cuisine}
              </span>
            )}
            <h3 className="font-display text-[22px] leading-tight font-bold">{r.title}</h3>
            <p className="text-sm leading-relaxed text-muted">{r.description}</p>
            <div className="border-t border-line pt-3 text-muted">
              <Meta r={r} />
            </div>
          </div>
        </button>
        <button
          aria-label={saved ? `Unsave ${r.title}` : `Save ${r.title}`}
          aria-pressed={saved}
          onClick={() => save(r)}
          className={`absolute right-3 top-3 grid size-11 place-items-center rounded-full bg-white shadow ${saved ? 'text-[#a04331] [&_svg]:fill-current' : 'text-ink'}`}
        >
          <Icon name="heart" size={19} />
        </button>
      </article>
    )
  }

  const ingredientsList = () => (
    <div className="space-y-5">
      <p className="text-sm text-muted">
        Source-listed ingredients are essential unless marked optional or supplied with an
        alternative. Substitutions shown here come from the source or an approved recipe rule.
      </p>
      {(
        [
          ['essential', 'Essential'],
          ['substitutable', 'Can be substituted'],
          ['optional', 'Optional'],
        ] as const
      ).map(([category, label]) => {
        const rows = session?.ingredient_groups?.[category] ?? []
        return (
          <section key={category} aria-label={label}>
            <h3 className="font-bold text-pine">{label}</h3>
            {rows.length ? (
              <ul className="divide-y divide-line">
                {rows.map((row, index) => {
                  const item = data?.ingredients.find(
                    (item) => item.ingredient_id === row.ingredient_id,
                  )
                  if (!item) return null
                  return (
                    <li key={row.ingredient_id ?? index} className="py-3 text-sm">
                      <div className="flex items-start justify-between gap-3">
                        <span>{item.name}</span>
                        <strong className="shrink-0 text-right">
                          {[item.quantity, item.unit].filter(Boolean).join(' ')}
                        </strong>
                      </div>
                      {row.remarks.map((note, i) => (
                        <p key={i} className="mt-1 text-sm text-muted">
                          {note}
                        </p>
                      ))}
                    </li>
                  )
                })}
              </ul>
            ) : (
              <p className="mt-2 text-sm text-muted">
                {category === 'substitutable'
                  ? 'No approved alternatives are recorded for this recipe.'
                  : 'None listed.'}
              </p>
            )}
          </section>
        )
      })}
    </div>
  )
  const stepAmounts = (item: Recipe['instructions'][number]) =>
    data?.ingredients
      .filter(
        (ingredient) =>
          ingredient.ingredient_id !== null &&
          item.quantity_hint_ids?.includes(ingredient.ingredient_id) &&
          ingredient.quantity,
      )
      .map((ingredient) =>
        [ingredient.quantity, ingredient.unit, ingredient.name].filter(Boolean).join(' '),
      )
      .join(' · ')
  const stepList = () => (
    <ol className="space-y-3">
      {data?.instructions.map((item, i) => (
        <li key={item.step_id} className="flex gap-3 text-sm">
          <span className="grid size-8 shrink-0 place-items-center rounded-full bg-moss font-bold">
            {i + 1}
          </span>
          <div>
            {item.title && <p className="mb-1 font-bold">{item.title}</p>}
            <p>{item.action}</p>
            {stepAmounts(item) && (
              <p className="mt-1 text-muted">
                <b>Use:</b> {stepAmounts(item)}
              </p>
            )}
            {view === 'cook' &&
              (() => {
                const conditions = data.cooking_conditions.find(
                  (row) => row.step_id === item.step_id,
                )
                const settings = [
                  conditions?.flame_intensity,
                  conditions?.temperature,
                  item.duration,
                  ...(item.equipment ?? []),
                ]
                  .filter(Boolean)
                  .join(' · ')
                return (
                  <>
                    {settings && <p className="mt-1 text-muted">{settings}</p>}
                    {conditions?.completion_indicator && (
                      <p className="mt-1">
                        <b>How to tell it’s done:</b> {conditions.completion_indicator}
                      </p>
                    )}
                  </>
                )
              })()}
            {!!item.monitoring_checks?.length && (
              <div className="mt-2">
                <b>While cooking</b>
                {item.monitoring_checks.map((text, j) => (
                  <p key={j}>{text}</p>
                ))}
              </div>
            )}
            {!!item.conditional_corrections?.length && (
              <div className="mt-2">
                <b>If something goes wrong</b>
                {item.conditional_corrections.map((text, j) => (
                  <p key={j}>{text}</p>
                ))}
              </div>
            )}
          </div>
        </li>
      ))}
    </ol>
  )
  const numeric = (
    label: string,
    action: string,
    payload: (value: number) => Record<string, unknown>,
  ) => (
    <form
      className="flex flex-wrap items-end gap-3"
      onSubmit={(e) => {
        e.preventDefault()
        void event(action, payload(Number(number)))
      }}
    >
      <label className="grid gap-1 text-sm font-bold">
        {label}
        <input
          key={action}
          className={field}
          type="number"
          min={1}
          step={1}
          required
          value={number}
          onChange={(e) => setNumber(e.target.value)}
        />
      </label>
      <button className={primary} disabled={!can(action)}>
        Confirm
      </button>
    </form>
  )
  async function askCookMate(suggested?: string) {
    const text = (suggested ?? message).trim()
    if (!text || busy || !session) return
    await run(async () => {
      setChatPending(true)
      setChatFailure('')
      setCancelingChat(false)
      cancelChat.current = false
      try {
        let next = await submit(view === 'cook' ? 'user_message' : 'question', { message: text })
        const newProposal = next.pending_proposal &&
          next.pending_proposal.proposal_id !== session.pending_proposal?.proposal_id
        const newQuestion = next.pending_question && next.pending_question !== session.pending_question
        if (cancelChat.current && (newProposal || newQuestion) && next.response.available_actions.includes('cancel'))
          next = await sendEvent(next, 'cancel')
        publish(next, view)
        if (!suggested) setMessage('')
      } catch {
        // The reply may have been saved even if the connection dropped.
        const latest = await readSession(session.session_id).catch(() => null)
        if (latest) publish(latest, view)
        setChatFailure('I couldn’t load the chat reply. You can keep cooking or try asking again.')
      } finally {
        setChatPending(false)
        setCancelingChat(false)
      }
    })
  }

  function cancelRequest() {
    if (chatPending) {
      cancelChat.current = true
      setCancelingChat(true)
      return
    }
    void run(async () => {
      if (!session) return
      // Reconcile first: an interrupted network request may have finished on the server.
      let next = await readSession(session.session_id)
      if (next.response.available_actions.includes('cancel')) next = await sendEvent(next, 'cancel')
      publish(next, view)
      setChatFailure('')
      setMessage('')
    })
  }

  async function startCooking() {
    await run(async () => {
      if (!session) return
      let next = session
      if (next.response.available_actions.includes('confirm_checklist')) {
        next = await submit('confirm_checklist', ref)
        syncSession(next)
      }
      if (
        next.response.type !== 'error' &&
        next.response.available_actions.includes('start_cooking')
      )
        next = await sendEvent(next, 'start_cooking', {
          recipe_id: next.recipe_id,
          version: next.version,
        })
      publish(next)
      if (next.response.type === 'error') setNotice(next.response.message)
    })
  }

  const chatForm = () => (
    <form
      className="flex flex-wrap gap-2 border-t border-line pt-4"
      onSubmit={(e) => {
        e.preventDefault()
        void askCookMate()
      }}
    >
      <input
        className={`${field} min-w-0 flex-1`}
        aria-label="Message CookMate"
        placeholder="Ask about this recipe…"
        value={message}
        onChange={(e) => setMessage(e.target.value)}
      />
      <button
        className={primary}
        disabled={!can(view === 'cook' ? 'user_message' : 'question') || !message.trim()}
      >
        Send
      </button>
    </form>
  )
  const proposalPanel = proposal && (
    <div className="my-4 rounded-xl bg-moss p-4 text-sm">
      <p className="font-bold">
        {proposal.summary ?? proposal.instruction ?? 'Review proposed changes'}
      </p>
      {proposal.reason && <p className="mt-2">{proposal.reason}</p>}
      {proposal.operations?.map((op, index) => (
        <p key={index} className="mt-1">
          {op.operation.replaceAll('_', ' ')}{' '}
          {[op.ingredient, op.original, op.replacement].filter(Boolean).join(' → ')}
        </p>
      ))}
      {proposal.adaptation?.expected_impact && (
        <div className="mt-3">
          <p className="font-bold">Expected impact</p>
          <p>Taste: {proposal.adaptation.expected_impact.taste}</p>
          <p>Texture: {proposal.adaptation.expected_impact.texture}</p>
          <p>Time: {proposal.adaptation.expected_impact.cooking_time}</p>
          {proposal.adaptation.expected_impact.appearance && (
            <p>Appearance: {proposal.adaptation.expected_impact.appearance}</p>
          )}
        </div>
      )}
      {!!proposal.preview?.instructions?.length && (
        <details className="mt-3">
          <summary className="cursor-pointer py-2 font-bold">Preview revised instructions</summary>
          <ol className="list-decimal space-y-1 pl-5">
            {proposal.preview.instructions.map((step) => (
              <li key={step.step_id}>{step.action}</li>
            ))}
          </ol>
        </details>
      )}
      {[...(proposal.notes ?? []), ...(proposal.alternatives ?? [])].map((note, index) => (
        <p key={index} className="mt-1">
          {note}
        </p>
      ))}
      <SourceDetails sources={proposal.sources} />
      <div className="mt-3 flex flex-wrap gap-2">
        <button
          className={primary}
          disabled={!can('accept_proposal')}
          onClick={() => void event('accept_proposal', { proposal_id: proposal.proposal_id })}
        >
          Approve
        </button>
        <button
          className={secondary}
          disabled={!can('reject_proposal')}
          onClick={() => void event('reject_proposal', { proposal_id: proposal.proposal_id })}
        >
          Keep original
        </button>
      </div>
    </div>
  )

  const chatPanel = session && r && (
    <aside
      aria-labelledby="cookmate-chat-title"
      className="flex h-[min(70dvh,42rem)] min-h-[28rem] min-w-0 flex-col rounded-2xl border border-line bg-white p-5 shadow-sm lg:sticky lg:top-6 lg:h-[calc(100dvh-3rem)] lg:max-h-[820px]"
    >
      <div className="border-b border-line pb-4">
        <div className="flex items-center gap-2 text-pine">
          <Icon name="chat" size={22} />
          <h2 id="cookmate-chat-title" className="font-display text-2xl font-bold">
            Ask CookMate
          </h2>
        </div>
        <p className="mt-1 text-sm text-muted">Recipe guide · {r.title}</p>
      </div>
      <div
        ref={chatLog}
        className="min-h-0 flex-1 space-y-3 overflow-y-auto py-4"
        role="log"
        aria-label="CookMate conversation"
        aria-live="polite"
      >
        {!session.conversation.length && (
          <p className="text-sm text-muted">
            Ask about ingredients, techniques or anything unclear in this recipe.
          </p>
        )}
        {session.conversation.map((item, i) => (
          <div
            key={i}
            className={`whitespace-pre-wrap rounded-xl p-3 text-sm ${item.role === 'user' ? 'ml-6 bg-pine text-white' : 'mr-2 bg-moss'}`}
          >
            <p>{item.content}</p>
            {item.role === 'assistant' && <SourceDetails sources={item.sources} />}
          </div>
        ))}
        {chatPending && (
          <p role="status" className="rounded-xl bg-moss p-3 text-sm">
            {cancelingChat
              ? 'Cancel requested. Waiting for the current request to finish safely…'
              : 'Looking into your question…'}
          </p>
        )}
        {chatFailure && (
          <p role="alert" className="rounded-xl bg-moss p-3 text-sm">
            {chatFailure}
          </p>
        )}
        {proposalPanel}
      </div>
      {(chatPending || (session.pending_question && !proposal)) && (
        <div className="mb-3 space-y-2">
          {!chatPending && (
            <p className="text-sm text-muted">
              You can ask again, or cancel this request to continue.
            </p>
          )}
          <button
            className={secondary}
            disabled={cancelingChat || (busy && !chatPending)}
            onClick={cancelRequest}
          >
            Cancel request
          </button>
        </div>
      )}
      {(view === 'custom' || (view === 'detail' && phase === 'recipe_review')) && customizationQuestions.length > 0 && (
        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Customization questions">
          {customizationQuestions.map(({ question }) => (
            <button key={question} type="button" className="rounded-full border border-line bg-transparent px-3 py-1 text-left text-xs text-pine"
              disabled={!can('question')} onClick={() => void askCookMate(question)}>
              {question}
            </button>
          ))}
        </div>
      )}
      {view === 'cook' && !!cooking?.suggested_questions?.length && (
        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Suggested questions">
          {cooking.suggested_questions.map((question) => (
            <button key={question} type="button" className="rounded-full border border-line bg-transparent px-3 py-1 text-left text-xs text-pine"
              disabled={!can('user_message')} onClick={() => void askCookMate(question)}>
              {question}
            </button>
          ))}
        </div>
      )}
      {chatForm()}
    </aside>
  )

  async function accountAction(action: string, data: Record<string, unknown> = {}) {
    setError('')
    try {
      await sync.current
      const res = await fetch('/kitchen-sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, ...data }),
      })
      const output = await res.json()
      if (!res.ok) {
        setError(output.error)
        return
      }
      window.location.reload()
    } catch {
      setError('Connection unavailable. Please try again.')
    }
  }
  return (
    <div className="min-h-dvh bg-paper text-ink">
      <header className="border-b border-line bg-[#fbfaf5]">
        <div className="mx-auto flex min-h-[68px] max-w-[1480px] items-center justify-between gap-3 px-5 md:px-9 xl:px-11">
          <button
            onClick={() => navigate('home')}
            className="flex min-h-11 items-center gap-2 font-display text-xl font-bold"
          >
            <span className="grid size-9 place-items-center rounded-xl bg-pine text-white">
              <Icon name="chef" />
            </span>
            CookMate<span className="text-[#9b523b]">.</span>
          </button>
          <button
            aria-label="My profile"
            onClick={() => go('profile')}
            className="flex min-h-11 items-center gap-2 text-sm font-bold"
          >
            <span className="hidden sm:inline">{email ? 'My kitchen' : 'Guest kitchen'}</span>
            <span className="grid size-9 place-items-center rounded-full border border-[#d4ddca] bg-moss text-pine">
              <Icon name="user" size={17} />
            </span>
          </button>
        </div>
        <nav
          aria-label="Kitchen"
          className="mx-auto flex max-w-[1480px] gap-1 overflow-x-auto px-5 pb-2 md:px-9 xl:px-11"
        >
          {nav.map(([id, label, icon]) => (
            <button
              key={id}
              aria-current={view === id ? 'page' : undefined}
              onClick={() => navigate(id)}
              className={`flex min-h-11 shrink-0 items-center gap-2 rounded-xl px-3 text-sm font-bold sm:px-4 ${view === id ? 'bg-[#dce6d5] text-pine' : 'text-muted hover:bg-moss'}`}
            >
              <Icon name={icon} size={17} />
              {label}
            </button>
          ))}
        </nav>
      </header>
      <main
        className={`mx-auto max-w-[1480px] px-5 pt-7 md:px-9 xl:px-11 ${view === 'prep' ? 'pb-40' : 'pb-20'}`}
        id="main"
      >
        {busy && (
          <p role="status" className="mb-3 text-sm text-muted">
            {preparing
              ? 'Preparing your recipe for guided cooking. The first preparation may take a moment…'
              : 'Working…'}
          </p>
        )}
        {notice && (
          <p role="status" className="mb-4 rounded-xl bg-moss p-3 text-sm">
            {notice}
            {sourceID !== null && !busy && (
              <button
                className={secondary + ' ml-3'}
                onClick={() => void run(async () => setReference(await readRecipe(sourceID)))}
              >
                View source recipe
              </button>
            )}
          </p>
        )}
        {(view === 'home' || view === 'browse' || view === 'saved') && (
          <>
            <div className="mb-6">
              <p className={`${eyebrow} mb-2 flex items-center gap-2 text-[#84543c]`}>
                <Icon name="spark" size={15} />
                {view === 'home' ? 'YOUR EVERYDAY COOKING COMPANION' : 'THE COOKMATE KITCHEN'}
              </p>
              <h1
                ref={headline}
                tabIndex={-1}
                className="font-display text-[clamp(2.2rem,4vw,3.35rem)] leading-[1.1] font-bold tracking-[-.045em] outline-none"
              >
                {view === 'home'
                  ? 'What shall we cook today?'
                  : view === 'browse'
                    ? 'Browse recipes'
                    : 'Saved recipes'}
              </h1>
              <p className="mt-2.5 text-[15px] text-muted">
                {view === 'home'
                  ? 'Find something delicious and cook with confidence.'
                  : view === 'browse'
                    ? 'Find a new favorite for whatever you’re craving.'
                    : 'Your favorites and customized plans, all in one place.'}
              </p>
            </div>
            {view !== 'saved' && (
              <form
                className="mb-6 flex min-h-[60px] items-center gap-2 rounded-[16px] border border-[#dce2d4] bg-[#fffefa] p-2 shadow-[0_3px_10px_#26382408] sm:gap-3"
                onSubmit={(e) => {
                  e.preventDefault()
                  setFilter('All recipes')
                  void discovery(
                    query.trim() ? 'search_recipes' : 'browse_recipes',
                    query.trim() ? { query: query.trim() } : {},
                    'browse',
                  )
                }}
              >
                <span className="grid size-10 shrink-0 place-items-center rounded-[10px] bg-moss text-pine">
                  <Icon name="spark" size={20} />
                </span>
                <input
                  aria-label="Describe a recipe craving"
                  placeholder="Try “something quick and comforting”"
                  className="min-w-0 flex-1 text-sm text-ink placeholder:text-muted sm:text-[15px]"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                <button className={`${primary} px-3! sm:px-5!`}>
                  Find recipes{' '}
                  <span className="hidden sm:inline">
                    <Icon name="arrow" size={17} />
                  </span>
                </button>
              </form>
            )}
            {view === 'home' && ready && localStorage.getItem(pointer + ':resume') && (
              <button className={`${secondary} mb-5`} disabled={busy} onClick={resume}>
                <Icon name="clock" /> Resume session
              </button>
            )}
            {view === 'home' && top && (
              <section className="relative isolate mb-7 min-h-[288px] overflow-hidden rounded-[20px] bg-[#1d382e] text-[#fffdf2] sm:min-h-[302px]">
                <div className="absolute inset-0 z-[-2] sm:left-[40%]">
                  <Photo key={top.image} r={top} hero />
                </div>
                <div className="absolute inset-0 z-[-1] bg-linear-to-r from-[#192f27] from-18% via-[#192f27]/95 via-43% to-[#162c22]/40 sm:from-32% sm:via-46% sm:to-transparent sm:to-80%" />
                <div className="relative max-w-[475px] p-6 sm:px-9 sm:py-7">
                  <span
                    className={`${eyebrow} inline-flex items-center gap-2 rounded-full bg-[#dce7cb] px-3 py-1.5 text-[#234131]`}
                  >
                    <Icon name="spark" size={13} /> Today’s pick
                  </span>
                  <h2 className="mb-2.5 mt-3 font-display text-[clamp(2.1rem,3.4vw,3.15rem)] leading-[1.02] font-bold tracking-[-.035em]">
                    {top.title}
                  </h2>
                  <p className="mb-3.5 max-w-[320px] text-sm leading-relaxed text-[#f5f3e8]">
                    {top.description}
                  </p>
                  <div className="mb-4 text-[#f3f3e8]">
                    <Meta r={top} />
                  </div>
                  <button
                    onClick={() => open(top.id)}
                    className="inline-flex min-h-11 items-center gap-3 rounded-[10px] bg-[#f8efda] px-4 text-sm font-bold text-[#203b2e] hover:bg-white"
                  >
                    View recipe <Icon name="arrow" size={17} />
                  </button>
                </div>
              </section>
            )}
            <div className="mb-3 flex flex-wrap items-end justify-between gap-x-4">
              <div>
                <h2 className="font-display text-[29px] font-bold tracking-tight">
                  {view === 'home'
                    ? 'You may want to try'
                    : view === 'saved'
                      ? `${verifiedSaved.length} saved`
                      : search
                        ? `Results for “${search}”`
                        : `Recipe collection · ${recommendations.length} recipes`}
                </h2>
              </div>
              {view === 'home' && (
                <button
                  className="flex min-h-11 items-center gap-2 text-sm font-bold text-pine"
                  onClick={() => navigate('browse')}
                >
                  Browse all recipes <Icon name="arrow" size={17} />
                </button>
              )}
              {search && view === 'browse' && (
                <button className={secondary} onClick={() => navigate('browse')}>
                  Clear search
                </button>
              )}
            </div>
            {view !== 'saved' && (
              <div className="mb-4 flex flex-wrap gap-2">
                {filters.map(([label, icon]) => (
                  <button
                    key={label}
                    aria-pressed={filter === label}
                    onClick={() => {
                      setFilter(label)
                      void discovery(
                        label === 'All recipes' ? 'browse_recipes' : 'search_recipes',
                        label === 'All recipes' ? {} : { query: filtersQuery[label] },
                        'browse',
                      )
                    }}
                    className={`flex min-h-11 items-center gap-1.5 rounded-full border px-3.5 text-sm font-bold ${filter === label ? 'border-pine bg-pine text-white' : 'border-line bg-[#fffefa] text-muted hover:bg-moss'}`}
                  >
                    {icon && <Icon name={icon} size={15} />} {label}
                  </button>
                ))}
              </div>
            )}
            {view === 'saved' ? (
              verifiedSaved.length ? (
                <div className="grid gap-4 sm:grid-cols-2 min-[1120px]:grid-cols-3">
                  {verifiedSaved.map((entry) => {
                    const item = library?.recipes
                      .map(display)
                      .find((recipe) => recipe.slug === entry.slug)
                    const title = entry.title || 'Saved recipe'
                    return card(
                      item ?? {
                        id: entry.slug,
                        slug: entry.slug,
                        title,
                        image: '',
                        description: '',
                        time: null,
                        difficulty: null,
                        cuisine: null,
                      },
                      entry,
                    )
                  })}
                </div>
              ) : (
                <div className={panel}>
                  <p>Tap a heart to save your first recipe.</p>
                </div>
              )
            ) : cards.length ? (
              <div className="grid gap-4 sm:grid-cols-2 min-[1120px]:grid-cols-3">
                {cards.map((recipe) => card(recipe))}
              </div>
            ) : (
              !top && (
                <div className={panel}>
                  <p>
                    {ready
                      ? session?.response.type === 'recipe_cards'
                        ? session.response.message
                        : 'Find recipes to get started.'
                      : 'Loading recipes…'}
                  </p>
                </div>
              )
            )}
            {view === 'browse' && visible < recommendations.length && (
              <button
                className={secondary + ' mt-5'}
                onClick={() => setVisible((count) => count + 24)}
              >
                Show more recipes ({Math.min(visible, recommendations.length)} of{' '}
                {recommendations.length})
              </button>
            )}
            {view === 'home' && JSON.stringify(profile) === JSON.stringify(fresh.profile) && (
              <button
                className={`${secondary} mt-5`}
                onClick={() => {
                  setSetup(true)
                  go('profile')
                }}
              >
                <Icon name="user" size={16} /> Personalize my kitchen
              </button>
            )}
          </>
        )}
        {view === 'history' && (
          <>
            <h1 ref={headline} tabIndex={-1} className="mb-5 font-display text-4xl font-bold">
              Cooking history
            </h1>
            <div className={panel}>
              {!history.length && (
                <p className="text-muted">Your finished dishes will appear here.</p>
              )}
              {history.map((h, i) => {
                return (
                  <div
                    key={i}
                    className="flex flex-wrap items-center justify-between gap-2 border-b border-line py-3"
                  >
                    <div>
                      <b>{h.title || h.slug}</b>
                      <p className="text-sm text-muted">
                        {new Date(h.date).toLocaleDateString()} {h.rating ? `· ${h.rating}/5` : ''}
                      </p>
                    </div>
                    <button className={secondary} disabled={busy} onClick={() => cookAgain(h.slug)}>
                      Cook again
                    </button>
                  </div>
                )
              })}
            </div>
          </>
        )}
        {view === 'profile' && (
          <>
            <h1 ref={headline} tabIndex={-1} className="mb-2 font-display text-4xl font-bold">
              My kitchen profile
            </h1>
            <p className="mb-5 text-muted">
              Tell CookMate what works in your kitchen. All preferences are optional.
            </p>
            <div className={`${panel} mb-4 flex flex-wrap items-center justify-between gap-3`}>
              <p className="text-sm font-bold">{email || 'Guest mode · saved on this browser'}</p>
              <div className="flex flex-wrap gap-2">
                {email ? (
                  <button className={secondary} onClick={() => void accountAction('logout')}>
                    Sign out
                  </button>
                ) : (
                  <button
                    className={secondary}
                    onClick={() => {
                      setError('')
                      setAccount(true)
                    }}
                  >
                    Sign in or create account
                  </button>
                )}
                <button
                  className={secondary}
                  onClick={() => {
                    setSetup(true)
                    setNotice('')
                  }}
                >
                  Kitchen setup
                </button>
              </div>
            </div>
            <form
              key={JSON.stringify(profile)}
              className={`${panel} grid gap-4 sm:grid-cols-2`}
              onSubmit={(e) => {
                e.preventDefault()
                const data = Object.fromEntries(new FormData(e.currentTarget))
                setKitchen((k) => cleanKitchen({ ...k, profile: data }))
                setSetup(false)
                setNotice('Your kitchen preferences are saved.')
              }}
            >
              {setup && (
                <p className="text-sm font-bold sm:col-span-2">
                  Quick setup · pick what fits, or skip straight to recipes.
                </p>
              )}
              {(
                [
                  ['experience', 'Cooking experience', ['Beginner', 'Intermediate', 'Confident']],
                  ['diet', 'Dietary preference', ['Anything', 'Vegetarian', 'Vegan']],
                  [
                    'cuisine',
                    'Favorite cuisine',
                    [
                      ...new Set([
                        'Any cuisine',
                        profile.cuisine,
                        ...recommendations.flatMap((r) => (r.cuisine ? [r.cuisine] : [])),
                      ]),
                    ],
                  ],
                  ['spice', 'Spice level', ['Mild', 'Medium', 'Hot']],
                ] as const
              ).map(([key, label, options]) => (
                <label key={key} className="grid gap-1 text-sm font-bold">
                  {label}
                  <select className={field} name={key} defaultValue={profile[key]}>
                    {options.map((o) => (
                      <option key={o}>{o}</option>
                    ))}
                  </select>
                </label>
              ))}
              <label className="grid gap-1 text-sm font-bold">
                Available equipment
                <input
                  name="equipment"
                  className={field}
                  defaultValue={profile.equipment}
                  maxLength={160}
                  placeholder="e.g. Air fryer, skillet"
                />
              </label>
              <label className="grid gap-1 text-sm font-bold sm:col-span-2">
                Allergies (comma-separated)
                <input
                  name="allergies"
                  className={field}
                  defaultValue={profile.allergies}
                  maxLength={160}
                  placeholder="e.g. eggs, dairy, sesame"
                />
                <span className="font-normal text-muted">
                  Always check ingredient labels; recommendations are not an allergy guarantee.
                </span>
              </label>
              <div className="flex flex-wrap gap-2">
                <button className={primary}>Save preferences</button>
                {setup && (
                  <button
                    type="button"
                    className={secondary}
                    onClick={() => {
                      setSetup(false)
                      go('home')
                    }}
                  >
                    Skip
                  </button>
                )}
              </div>
            </form>
          </>
        )}
        {r && data && session && ['detail', 'custom', 'prep', 'cook', 'done'].includes(view) && (
          <>
            <button
              className="mb-2 flex min-h-11 items-center gap-2 text-sm font-bold text-pine"
              disabled={busy}
              onClick={() => {
                if (can('back_to_review')) void event('back_to_review')
                else if (view === 'custom' && can('cancel')) void event('cancel')
                else if (view === 'custom' && phase === 'recipe_review') go('detail')
                else navigate('home')
              }}
            >
              <span className="rotate-180">
                <Icon name="arrow" size={16} />
              </span>
              {view === 'cook'
                ? 'Exit to kitchen (progress saved)'
                : view === 'detail' || view === 'done'
                  ? 'Back to Discover'
                  : 'Back to recipe'}
            </button>
            <div
              className={
                ['detail', 'custom', 'prep', 'cook'].includes(view)
                  ? 'grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(300px,350px)] xl:grid-cols-[minmax(0,1fr)_380px]'
                  : ''
              }
            >
              <div className="min-w-0 space-y-4">
                {view === 'detail' && (
                  <>
                    <div className={`${panel} mb-5 grid gap-5 md:grid-cols-2`}>
                      <div className="relative min-h-60 overflow-hidden rounded-xl">
                        <Photo key={r.image} r={r} />
                      </div>
                      <div className="self-center">
                        <p className={`${eyebrow} mb-2 text-[#84543c]`}>
                          {r.cuisine ? r.cuisine + ' · ' : ''}Recipe overview
                        </p>
                        <h1
                          ref={headline}
                          tabIndex={-1}
                          className="font-display text-4xl font-bold"
                        >
                          {r.title}
                        </h1>
                        <p className="my-3 text-muted">{r.description}</p>
                        <Meta r={r} />
                        {(session.cooking_methods?.length ?? 0) > 1 && (
                          <label className="mt-4 grid gap-2 text-sm font-bold">
                            Cooking method
                            <select
                              className={field}
                              value={data.method_id ?? 'primary'}
                              disabled={!can('select_cooking_method')}
                              onChange={(e) =>
                                void event('select_cooking_method', {
                                  ...ref,
                                  method_id: e.target.value,
                                })
                              }
                            >
                              {session.cooking_methods?.map((method) => (
                                <option key={method.id} value={method.id}>
                                  {method.name}
                                </option>
                              ))}
                            </select>
                          </label>
                        )}
                        <div className="mt-5 flex flex-wrap gap-2">
                          <button
                            className={primary}
                            disabled={!can('accept_recipe')}
                            onClick={() => void event('accept_recipe')}
                          >
                            Choose this recipe <Icon name="arrow" />
                          </button>
                          <button
                            className={secondary}
                            onClick={() => save(r)}
                            aria-pressed={sealed}
                          >
                            <Icon name="heart" />
                            {sealed ? 'Saved' : 'Save'}
                          </button>
                          <button
                            className={secondary}
                            disabled={busy}
                            onClick={() =>
                              void run(async () => {
                                if (session.recipe_id !== null)
                                  setReference(await readRecipe(session.recipe_id))
                              })
                            }
                          >
                            Original recipe and credits
                          </button>
                        </div>
                      </div>
                    </div>
                  </>
                )}
                {view === 'prep' && (
                  <section className={`${panel} mb-5`}>
                    <p className={`${eyebrow} mb-2 text-[#84543c]`}>Before you cook</p>
                    <h1 ref={headline} tabIndex={-1} className="font-display text-4xl font-bold">
                      Get your kitchen ready
                    </h1>
                    <p className="my-3 text-muted">
                      Choose your servings, then review the ingredients and equipment.
                    </p>
                    {!!info?.remarks.length && (
                      <details className="my-3 text-sm text-muted">
                        <summary className="cursor-pointer py-2 font-bold">Recipe notes</summary>
                        {info.remarks.map((note, index) => (
                          <p key={index} className="my-2">
                            {note}
                          </p>
                        ))}
                      </details>
                    )}
                    <p className="my-3 text-sm font-bold text-pine">
                      {phase === 'serving_selection'
                        ? '1. Choose your servings'
                        : session.checklist_confirmed
                          ? '2. Ready to start cooking'
                          : '2. Review your ingredients'}
                    </p>
                    {actions.includes('confirm_serving_baseline') ? (
                      numeric('Starting servings', 'confirm_serving_baseline', (servings) => ({
                        ...ref,
                        servings,
                      }))
                    ) : actions.includes('set_servings') &&
                      (phase === 'serving_selection' || editingServings) ? (
                      numeric(
                        servings ? `Servings (current: ${servings})` : 'Servings',
                        'set_servings',
                        (servings) => ({ servings }),
                      )
                    ) : (
                      <div className="flex flex-wrap items-center gap-3">
                        <p className="font-bold">
                          {session.servings
                            ? `Servings confirmed: ${session.servings}`
                            : 'Resolve your chat request, then choose your servings.'}
                        </p>
                        {can('set_servings') && (
                          <button
                            className={secondary}
                            onClick={() => {
                              setNumber(String(session.servings ?? ''))
                              setEditingServings(true)
                            }}
                          >
                            Change servings
                          </button>
                        )}
                      </div>
                    )}
                    {phase === 'final_review' && (
                      <p className="mt-3 text-sm text-muted">
                        {session.checklist_confirmed
                          ? 'Your ingredients are confirmed. Start cooking when you’re ready.'
                          : 'Review the ingredients and equipment below. Start cooking confirms you’re ready and opens the first step.'}
                      </p>
                    )}
                  </section>
                )}
                {(view === 'detail' || view === 'custom' || view === 'prep') && (
                  <div className="grid gap-4 xl:grid-cols-2">
                    <section className={panel}>
                      <h2 className="mb-3 font-display text-2xl font-bold">Ingredients</h2>
                      {ingredientsList()}
                      <h3 className="my-2 font-bold">Equipment</h3>
                      <p className="text-sm text-muted">
                        {data.equipment.map((item) => item.name).join(' · ')}
                      </p>
                    </section>
                    <section className={panel}>
                      <h2 className="mb-4 font-display text-2xl font-bold">
                        Cooking plan{' '}
                        {r.time && <span className="text-sm text-muted">· {r.time}</span>}
                      </h2>
                      {view === 'detail' ? (
                        <ol className="space-y-3" aria-label="Recipe outline">
                          {overviewPlan(data).map((label, index) => (
                            <li key={index} className="flex items-start gap-3 text-sm">
                              <span className="grid size-8 shrink-0 place-items-center rounded-full bg-moss font-bold">
                                {index + 1}
                              </span>
                              <span className="pt-1.5">{label}</span>
                            </li>
                          ))}
                        </ol>
                      ) : (
                        stepList()
                      )}
                      <div className="mt-5">
                        <RecipeGuidance recipe={data} />
                      </div>
                    </section>
                  </div>
                )}
                {view === 'prep' && phase === 'final_review' && (
                  <section
                    aria-label="Preparation actions"
                    className={`${panel} mt-5 flex flex-wrap items-center justify-between gap-3`}
                  >
                    <p className="text-sm text-muted">
                      {session.pending_question || proposal
                        ? 'Resolve or cancel your chat request before cooking.'
                        : 'Ready with your ingredients and equipment?'}
                    </p>
                    <button
                      className={primary}
                      disabled={
                        busy ||
                        editingServings ||
                        (!can('confirm_checklist') && !can('start_cooking'))
                      }
                      onClick={() => void startCooking()}
                    >
                      Start cooking <Icon name="arrow" />
                    </button>
                    {editingServings && (
                      <p className="text-sm">
                        Confirm your new serving quantity above to continue.
                      </p>
                    )}
                  </section>
                )}
                {view === 'cook' && cooking && (
                  <section className={`${panel} min-w-0`}>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className={`${eyebrow} text-[#84543c]`}>
                        {step
                          ? `Step ${data.instructions.indexOf(step) + 1} of ${data.instructions.length} · `
                          : ''}
                        {r.title}
                      </p>
                      <button
                        className={secondary}
                        aria-expanded={outline}
                        aria-controls="recipe-instructions"
                        onClick={() => setOutline((open) => !open)}
                      >
                        All instructions
                      </button>
                    </div>
                    <progress
                      className="my-4 h-2 w-full accent-pine"
                      aria-label="Cooking progress"
                      value={cooking.completed_steps.length}
                      max={data.instructions.length}
                    />
                    <h1 ref={headline} tabIndex={-1} className="font-display text-4xl font-bold">
                      {paused
                        ? 'Cooking paused'
                        : (step?.title ?? cooking.schedule.stage?.name ?? 'Cooking')}
                    </h1>
                    {step && !paused && (
                      <>
                        <p className="my-3 flex flex-wrap gap-3 text-sm font-bold">
                          {[
                            condition?.temperature,
                            condition?.flame_intensity,
                            step.duration,
                            ...(step.equipment ?? []),
                          ]
                            .filter(Boolean)
                            .map((value, i) => (
                              <span key={i} className="rounded-full bg-moss px-3 py-1.5">
                                {value}
                              </span>
                            ))}
                        </p>
                        <p className="mb-4 text-lg leading-relaxed">{step.action}</p>
                        {stepAmounts(step) && (
                          <p className="mb-3 text-sm">
                            <b>Use:</b> {stepAmounts(step)}
                          </p>
                        )}
                        <section className="my-4" aria-label="Photos for this step">
                          <h2 className="mb-2 text-sm font-bold">Photos for this step</h2>
                          {!!cooking.step_assistance?.images?.length ? (
                            <div className="grid gap-4 sm:grid-cols-2">
                              {cooking.step_assistance.images.map((photo) => (
                                <StepPhotograph key={photo.url} photo={photo} />
                              ))}
                            </div>
                          ) : (
                            <p className="text-sm text-muted">
                              No verified source photo is available for this step.
                            </p>
                          )}
                          {!!cooking.step_assistance?.images?.length &&
                            cooking.step_assistance.portion_adjusted && (
                              <p className="mt-2 text-xs text-muted">
                                Source photos show the original batch. Use the ingredient quantities
                                for your chosen servings.
                              </p>
                            )}
                        </section>
                        {!!step.monitoring_checks?.length && (
                          <div className="my-3 rounded-xl bg-moss p-3 text-sm">
                            <h2 className="font-bold">While cooking</h2>
                            <ul className="mt-1 space-y-1">
                              {step.monitoring_checks.map((check, i) => (
                                <li key={i}>{check}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {!!step.conditional_corrections?.length && (
                          <div className="my-3 rounded-xl bg-moss p-3 text-sm">
                            <h2 className="font-bold">If something goes wrong</h2>
                            <ul className="mt-1 space-y-1">
                              {step.conditional_corrections.map((correction, i) => (
                                <li key={i}>{correction}</li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {condition?.completion_indicator && (
                          <p className="mb-2 rounded-xl bg-moss p-3 text-sm">
                            <b>How to tell it’s done:</b> {condition.completion_indicator}
                          </p>
                        )}
                        {!data.method_id && cooking.schedule.primary?.tip && (
                          <p className="my-2 text-sm">{cooking.schedule.primary.tip}</p>
                        )}
                        {!!stepTips.length && (
                          <div className="my-3 rounded-xl border border-line p-3 text-sm">
                            <h2 className="font-bold">
                              {stepTips.length === 1 ? 'Pro tip' : 'Pro tips'}
                            </h2>
                            <ul className="mt-1 space-y-2">
                              {stepTips.map((tip) => (
                                <li key={tip.text}>
                                  {tip.text}
                                  {tip.source && (
                                    <>
                                      {' '}
                                      <a
                                        className="underline"
                                        href={tip.source}
                                        target="_blank"
                                        rel="noreferrer"
                                      >
                                        Source
                                      </a>
                                    </>
                                  )}
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}
                        {!!cooking.glossary?.length && (
                          <details className="my-3 rounded-xl border border-line p-3 text-sm">
                            <summary className="cursor-pointer font-bold">Cooking terms</summary>
                            <dl className="mt-2 space-y-2">
                              {cooking.glossary.map(({ term, definition }) => (
                                <div key={term}>
                                  <dt className="font-bold">{term}</dt>
                                  <dd>{definition}</dd>
                                </div>
                              ))}
                            </dl>
                          </details>
                        )}
                        {cooking.schedule.primary?.recovery.map((item, i) => (
                          <p key={i} className="my-2 rounded-xl bg-moss p-3 text-sm">
                            {item}
                          </p>
                        ))}
                        <details className="my-3">
                          <summary className="min-h-11 cursor-pointer py-2 text-sm font-bold">
                            Ingredient quantities{servings ? ` for ${servings}` : ''}
                          </summary>
                          {ingredientsList()}
                        </details>
                      </>
                    )}
                    {cooking.schedule.parallel && (
                      <p className="my-2 text-sm">
                        <b>While you wait:</b> {cooking.schedule.parallel.action}
                      </p>
                    )}
                    {can('start_step') &&
                      [...cooking.active_steps, ...cooking.available_steps]
                        .filter((id) => id !== step?.step_id)
                        .map((id) => (
                          <button
                            className={secondary + ' mr-2 mt-2'}
                            key={id}
                            onClick={() => void event('start_step', { step_id: id })}
                          >
                            {cooking.active_steps.includes(id) ? 'View' : 'Start'} step{' '}
                            {data.instructions.findIndex((item) => item.step_id === id) + 1}
                          </button>
                        ))}
                    <div className="mt-5 flex flex-wrap gap-2">
                      <button
                        className={secondary}
                        disabled={!can('previous_step')}
                        onClick={() => void event('previous_step')}
                      >
                        Back
                      </button>
                      {actions.includes('return_to_active') && (
                        <button
                          className={secondary}
                          disabled={busy}
                          onClick={() => void event('return_to_active')}
                        >
                          Return to active step
                        </button>
                      )}
                      <button
                        className={secondary}
                        disabled={!can('pause_cooking') && !can('resume_cooking')}
                        onClick={() => void event(paused ? 'resume_cooking' : 'pause_cooking')}
                      >
                        {paused ? 'Resume cooking' : 'Pause'}
                      </button>
                      {actions.includes('finish_cooking') ? (
                        <button
                          className={primary}
                          disabled={!can('finish_cooking')}
                          onClick={() => void event('finish_cooking')}
                        >
                          Finish cooking <Icon name="check" />
                        </button>
                      ) : (
                        <button
                          className={primary}
                          disabled={!can('complete_step') || !step}
                          onClick={() => void event('complete_step', { step_id: step?.step_id })}
                        >
                          Done <Icon name="check" />
                        </button>
                      )}
                    </div>
                    {outline && (
                      <section
                        id="recipe-instructions"
                        aria-label="All instructions"
                        className="mt-5 border-t border-line pt-5"
                      >
                        <h2 className="mb-4 font-display text-2xl font-bold">All instructions</h2>
                        {stepList()}
                        <div className="mt-5">
                          <RecipeGuidance recipe={data} />
                        </div>
                      </section>
                    )}
                  </section>
                )}
                {view === 'detail' && article && article.recipe_id === session.recipe_id && (
                  <PublisherExtras recipe={article} />
                )}
                {view === 'detail' && !!currentArticle?.extras?.complementary_dishes.length && (
                  <section className={panel} aria-label="Complementary dishes">
                    <h2 className="mb-3 font-display text-2xl font-bold">Serve with</h2>
                    <DishLinks
                      dishes={currentArticle.extras.complementary_dishes}
                      recipes={library?.recipes ?? []}
                      onOpen={open}
                      busy={busy}
                    />
                  </section>
                )}
                {view === 'detail' && overviewFaqs.length > 0 && (
                  <section className={panel} aria-label="Recipe FAQs">
                    <h2 className="mb-3 font-display text-2xl font-bold">Recipe FAQs</h2>
                    <FaqList entries={overviewFaqs} />
                  </section>
                )}
                {view === 'detail' && !!currentArticle?.extras?.alternative_dishes.length && (
                  <section className={panel} aria-label="Alternative dishes">
                    <h2 className="mb-3 font-display text-2xl font-bold">Alternative dishes</h2>
                    <div className="grid gap-4 sm:grid-cols-2">
                      {[
                        ...new Set(
                          currentArticle.extras.alternative_dishes.map(
                            (dish) => dish.catalog_recipe_id,
                          ),
                        ),
                      ].flatMap((id) => {
                        const target = library?.recipes.find(
                          (recipe) => recipe.recipe_id === id && recipe.cookable !== false,
                        )
                        return target ? [card(display(target))] : []
                      })}
                    </div>
                    <ul className="mt-3 space-y-2 text-sm">
                      {currentArticle.extras.alternative_dishes
                        .filter(
                          (dish) =>
                            !library?.recipes.some(
                              (recipe) =>
                                recipe.recipe_id === dish.catalog_recipe_id &&
                                recipe.cookable !== false,
                            ),
                        )
                        .map((dish) => (
                          <li key={dish.url}>{dish.title}</li>
                        ))}
                    </ul>
                  </section>
                )}
                {view === 'detail' && currentArticle?.similar_recipes !== undefined && (
                  <section className={panel} aria-label="Similar recipes">
                    <h2 className="mb-3 font-display text-2xl font-bold">Similar recipes</h2>
                    {currentArticle.similar_recipes.length ? (
                      <div className="grid gap-4 sm:grid-cols-2">
                        {currentArticle.similar_recipes.map((recipe) => card(display(recipe)))}
                      </div>
                    ) : (
                      <p className="text-sm text-muted">This is a unique dish!</p>
                    )}
                  </section>
                )}
              </div>
              {['detail', 'custom', 'prep', 'cook'].includes(view) && chatPanel}
            </div>
            {view === 'done' && (
              <section className={`${panel} mx-auto max-w-2xl text-center`}>
                <div className="mx-auto mb-3 grid size-16 place-items-center rounded-full bg-moss">
                  <Icon name="chef" size={34} />
                </div>
                <h1 ref={headline} tabIndex={-1} className="font-display text-4xl font-bold">
                  You made it!
                </h1>
                <p className="my-3 text-muted">You cooked {r.title}. Take a moment to enjoy it.</p>
                <div className="my-4 text-left">
                  <RecipeGuidance recipe={data} extras={currentArticle?.extras} prominent />
                </div>
                {completionFaqs.length > 0 && (
                  <section className="my-5 text-left" aria-label="Storage and reheating questions">
                    <h2 className="mb-2 font-display text-2xl font-bold">Storage and reheating questions</h2>
                    <FaqList entries={completionFaqs} />
                  </section>
                )}
                {!!currentArticle?.extras?.complementary_dishes.some((dish) =>
                  library?.recipes.some(
                    (recipe) =>
                      recipe.recipe_id === dish.catalog_recipe_id && recipe.cookable !== false,
                  ),
                ) && (
                  <section
                    className="my-5 rounded-xl border border-line p-4 text-left"
                    aria-label="Cook a complementary dish"
                  >
                    <h2 className="mb-3 font-display text-2xl font-bold">
                      Cook a dish to go with it
                    </h2>
                    <DishLinks
                      dishes={currentArticle.extras.complementary_dishes.filter((dish) =>
                        library?.recipes.some(
                          (recipe) =>
                            recipe.recipe_id === dish.catalog_recipe_id &&
                            recipe.cookable !== false,
                        ),
                      )}
                      recipes={library?.recipes ?? []}
                      onOpen={open}
                      busy={busy}
                    />
                  </section>
                )}
                {session.feedback ? (
                  <p className="my-3">Your rating: {session.feedback.rating}/5</p>
                ) : (
                  <>
                    <p className="mt-4 text-sm font-bold">How did it turn out? (Optional)</p>
                    <label className="mx-auto my-3 block max-w-md text-left text-sm font-bold">
                      Comments (optional)
                      <textarea
                        className={`${field} mt-1 min-h-24`}
                        maxLength={1000}
                        value={feedbackComment}
                        onChange={(e) => setFeedbackComment(e.target.value)}
                      />
                    </label>
                    <div className="my-3 flex flex-wrap justify-center gap-2">
                      {[1, 2, 3, 4, 5].map((rating) => (
                        <button
                          key={rating}
                          aria-label={`Rate ${rating} out of 5`}
                          disabled={!can('submit_feedback')}
                          className={secondary}
                          onClick={() =>
                            void event('submit_feedback', {
                              rating,
                              comment: feedbackComment.trim() || null,
                            })
                          }
                        >
                          {rating}
                        </button>
                      ))}
                    </div>
                  </>
                )}
                <div className="flex flex-wrap justify-center gap-2">
                  <button
                    className={secondary}
                    onClick={() => {
                      save(r, { session_id: session.session_id, revision: session.revision })
                      setNotice('Your customized recipe is saved.')
                    }}
                  >
                    Save this version
                  </button>
                  {actions.includes('end_session') && (
                    <button
                      className={secondary}
                      disabled={busy}
                      onClick={() => void event('end_session')}
                    >
                      End session
                    </button>
                  )}
                  <button className={primary} onClick={() => navigate('home')}>
                    Back to Discover <Icon name="arrow" />
                  </button>
                  <button className={secondary} onClick={() => navigate('browse')}>
                    Cook something else
                  </button>
                </div>
              </section>
            )}
          </>
        )}
      </main>
      {reference && (
        <Modal title={reference.recipe_name ?? 'Recipe'} close={() => setReference(null)}>
          <p className="mb-4 rounded-xl bg-moss p-3 text-sm">
            This is the original source recipe. Guided cooking uses a validated copy of these
            ingredients and instructions.
          </p>
          {!!reference.ingredients.length && (
            <>
              <h3 className="font-bold">Ingredients</h3>
              <ul className="my-3 list-disc space-y-1 pl-5 text-sm">
                {reference.ingredients.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
              </ul>
            </>
          )}
          {!!reference.instructions.length && (
            <>
              <h3 className="font-bold">Instructions</h3>
              <ol className="my-3 list-decimal space-y-3 pl-5 text-sm">
                {reference.instructions.map((item, index) => (
                  <li key={index}>{item}</li>
                ))}
              </ol>
            </>
          )}
          {reference.text && (
            <p className="whitespace-pre-wrap text-sm leading-relaxed">{reference.text}</p>
          )}
          {reference.procedure && <RecipeGuidance recipe={reference.procedure} />}
          <PublisherExtras recipe={reference} />
          <p className="mt-5 text-xs text-muted">
            {[reference.credit, reference.license].filter(Boolean).join(' · ')}
          </p>
          {reference.source && /^https?:\/\//.test(reference.source) && (
            <a
              className="mt-2 inline-block text-sm font-bold text-pine underline"
              href={reference.source}
              target="_blank"
              rel="noreferrer"
            >
              View original source
            </a>
          )}
        </Modal>
      )}
      {account && (
        <Modal
          title={signup ? 'Create an account' : 'Sign in to your kitchen'}
          close={() => setAccount(false)}
        >
          <form
            className="grid gap-3"
            onSubmit={(e) => {
              e.preventDefault()
              void accountAction(
                signup ? 'signup' : 'login',
                Object.fromEntries(new FormData(e.currentTarget)),
              )
            }}
          >
            <label className="grid gap-1 text-sm font-bold">
              Email
              <input name="email" type="email" required autoComplete="email" className={field} />
            </label>
            <label className="grid gap-1 text-sm font-bold">
              Password
              <input
                name="password"
                type="password"
                required
                minLength={8}
                autoComplete={signup ? 'new-password' : 'current-password'}
                className={field}
              />
            </label>
            {error && (
              <p role="alert" className="text-sm text-[#9d3425]">
                {error}
              </p>
            )}
            <button className={primary}>{signup ? 'Create account' : 'Sign in'}</button>
            <button
              type="button"
              className={secondary}
              onClick={() => {
                setSignup(!signup)
                setError('')
              }}
            >
              {signup ? 'Already have an account? Sign in' : 'New here? Create an account'}
            </button>
          </form>
        </Modal>
      )}
    </div>
  )
}
