import type { Recipe } from './api/types'

// A display outline only. Cooking continues to use every original instruction.
const words = [
  ['prep', 'Rinse', /\brins\w*/i],
  ['prep', 'Wash', /\bwash\w*/i],
  ['prep', 'Peel', /\bpeel\w*/i],
  ['prep', 'Chop', /\bchop\w*/i],
  ['prep', 'Grate', /\bgrat\w*/i],
  ['prep', 'Soak', /\bsoak\w*/i],
  ['prep', 'Drain', /\bdrain\w*/i],
  ['prep', 'Marinate', /\bmarinat\w*/i],
  ['heat', 'Heat', /\bheat\w*/i],
  ['heat', 'Sauté', /\bsaut[eé]\w*/i],
  ['heat', 'Fry', /\bfr(?:y|i)\w*/i],
  ['heat', 'Toast', /\btoast\w*/i],
  ['heat', 'Roast', /\broast\w*/i],
  ['heat', 'Cook', /\bcook\w*/i],
  ['heat', 'Simmer', /\bsimmer\w*/i],
  ['heat', 'Boil', /\bboil\w*/i],
  ['heat', 'Bake', /\bbak\w*/i],
  ['heat', 'Steam', /\bsteam\w*/i],
  ['heat', 'Temper', /\btemper\w*/i],
  ['blend', 'Grind', /\bgrind\w*/i],
  ['blend', 'Blend', /\bblend\w*/i],
  ['blend', 'Mash', /\bmash\w*/i],
  ['combine', 'Mix', /\bmix\w*/i],
  ['combine', 'Stir', /\bstir\w*/i],
  ['combine', 'Add', /\badd\w*/i],
  ['combine', 'Knead', /\bknead\w*/i],
  ['combine', 'Roll', /\broll\w*/i],
  ['combine', 'Shape', /\bshap\w*/i],
  ['finish', 'Rest', /\brest\w*/i],
  ['finish', 'Cool', /\bcool\w*/i],
  ['finish', 'Fluff', /\bfluff\w*/i],
  ['finish', 'Garnish', /\bgarnish\w*/i],
] as const

type Group = { key: string; labels: string[] }
const join = (labels: string[]) =>
  labels.length < 2 ? labels[0] : labels.slice(0, -1).join(', ') + ' & ' + labels.at(-1)

export function overviewPlan(recipe: Recipe): string[] {
  const groups: Group[] = []
  for (const step of recipe.instructions) {
    const heading = step.article_sources?.[0]?.heading
      ?.split(' / ')
      .at(-1)
      ?.replace(/\([^)]*\)/g, '')
      .trim()
    const matches = words
      .flatMap(([kind, label, pattern]) => {
        const match = pattern.exec(step.action)
        return match ? [{ kind, label, index: match.index }] : []
      })
      .sort((a, b) => a.index - b.index)
    const previous = groups.at(-1)
    const family = matches[0]?.kind
    const key = heading ?? (family === 'combine' && previous ? previous.key : (family ?? 'other'))
    const labels = heading
      ? [heading]
      : matches.length
        ? matches.slice(0, 3).map((match) => match.label)
        : [(step.title ?? step.action.split(/[.!?;]/)[0]).split(/\s+/).slice(0, 6).join(' ')]
    if (previous?.key === key)
      previous.labels = [...new Set([...previous.labels, ...labels])].slice(0, 4)
    else groups.push({ key, labels: [...new Set(labels)] })
  }
  const size = Math.max(1, Math.ceil(groups.length / 6))
  const outline: string[] = []
  for (let i = 0; i < groups.length; i += size) {
    const labels = [...new Set(groups.slice(i, i + size).flatMap((group) => group.labels))].slice(
      0,
      4,
    )
    outline.push(join(labels))
  }
  return outline
}
