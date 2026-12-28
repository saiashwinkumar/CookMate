import type { Recipe } from './api/types'

const action =
  /\b(?:rinse|wash|peel|chop|grate|slice|soak|drain|marinate|heat|saut[eé]|fry|toast|roast|cook|simmer|boil|bake|steam|temper|grind|blend|mash|mix|stir|add|knead|roll|shape|rest|cool|fluff|garnish|pour|transfer|combine|press|whisk)\b/gi
const prep = /^(rinse|wash|peel|chop|grate|slice|soak|drain|marinate)$/i
const heat = /^(heat|saut[eé]|fry|toast|roast|cook|simmer|boil|bake|steam|temper)$/i
const processing = /^(grind|blend|mash|knead|roll|shape)$/i

const quantity =
  /^(?:\d[\d¼½¾⅓⅔./]*|[¼½¾⅓⅔])(?:\s*(?:to|[–-])\s*(?:\d[\d¼½¾⅓⅔./]*|[¼½¾⅓⅔]))?\s*(?:(?:cups?|tbsps?|tsps?|tablespoons?|teaspoons?|grams?|kg|ml)\s+(?:of\s+)?)?(?=\p{L})/iu
const fragment =
  /^(?:and|or|to|with|in|into|on|then|off|well|often|gently|occasionally|thoroughly|frequently)\b/i

function actionPhrase(sentence: string) {
  const matches = [...sentence.matchAll(action)]
  const phrases: string[] = []
  let connected: string[] = []
  for (let i = 0; i < matches.length; i++) {
    const verb = matches[i]
    const end = matches[i + 1]?.index ?? sentence.length
    const tail = sentence.slice(verb.index + verb[0].length, end)
    const object = tail
      .replace(/\([^)]*\)/g, '')
      .split(/\b(?:until|till|over|for \d|on (?:a |the )?(?:low|medium|high)|then)\b|[,;.!?]/i)[0]
      .trim()
      .replace(quantity, '')
      .replace(/^[,\s]+|[,\s]+$/g, '')
      .split(/\s+/)
      .slice(0, 8)
      .join(' ')
      .replace(/(?:\s+(?:and|or|to|with|in|into|on|the|a|an|before))+\s*$/i, '')
    const word = verb[0].toLowerCase()
    const result = processing.test(word) && /^(?:to|into) (?:a |the )?[\w -]{3,}$/i.test(object)
    if (!object || (fragment.test(object) && !result)) {
      connected = /^[\s,&]*(?:(?:and|or)\s*)?$/i.test(tail) ? [...connected, word] : []
      continue
    }
    const verbs = [...new Set([...connected, word])]
    const phrase = verbs.length > 1 ? verbs.slice(0, -1).join(', ') + ' and ' + verbs.at(-1) : word
    phrases.push(phrase + ' ' + object)
    connected = []
  }
  return phrases.find((phrase) => processing.test(phrase.split(' ')[0])) ?? phrases[0] ?? ''
}

function shortAction(text: string) {
  const sentences = text.split(/(?<=[.!?])\s+/)
  return (
    sentences.map(actionPhrase).find(Boolean) ??
    sentences[0]
      .replace(/[.!?]$/, '')
      .trim()
      .split(/\s+/)
      .slice(0, 9)
      .join(' ')
  )
}

// This outline is display-only. Detailed cooking keeps every reviewed instruction.
export function overviewPlan(recipe: Recipe): string[] {
  const groups: { key: string; phrases: string[]; size: number }[] = []
  for (const step of recipe.instructions) {
    const headings = step.article_sources?.[0]?.heading?.split(' / ') ?? []
    const heading = headings.length > 1 ? headings.at(-1) : undefined
    const phrase = shortAction(step.action)
    const verb = [...phrase.matchAll(action)][0]?.[0] ?? ''
    const previous = groups.at(-1)
    const key =
      heading ??
      (prep.test(verb)
        ? 'prep'
        : heat.test(verb)
          ? 'heat'
          : processing.test(verb)
            ? 'process'
            : (previous?.key ?? 'other'))
    if (!phrase) continue
    if (previous?.key === key && (heading || previous.size < 4)) {
      previous.size++
      if (!previous.phrases.includes(phrase)) previous.phrases.push(phrase)
    } else {
      groups.push({ key, phrases: [phrase], size: 1 })
    }
  }
  const groupSize = Math.max(1, Math.ceil(groups.length / 6))
  const outline: string[] = []
  for (let i = 0; i < groups.length; i += groupSize) {
    const phrases = groups.slice(i, i + groupSize).flatMap((group) => group.phrases)
    const next =
      phrases
        .slice(1)
        .find((phrase) =>
          /\b(?:saut[eé]|fry|grind|blend|bake|simmer|steam|temper)\b/i.test(phrase),
        ) ?? phrases.at(-1)
    const text =
      phrases.length > 1 && next !== phrases[0]
        ? `${phrases[0]}, then ${next?.toLowerCase()}`
        : phrases[0]
    outline.push(text.charAt(0).toUpperCase() + text.slice(1))
  }
  return outline
}
