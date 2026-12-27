import type { CollectionConfig, Field } from 'payload'
import { revalidatePath } from 'next/cache'

const staff: NonNullable<CollectionConfig['access']>['create'] = ({ req }) => req.user?.collection === 'admins'
const text = (name: string): Field => ({ name, type: 'text', required: true })
function refresh() {
  // The CLI runs outside the Next.js request lifecycle.
  try { revalidatePath('/') } catch {}
}
export const Recipes: CollectionConfig = {
  slug: 'recipes',
  admin: { useAsTitle: 'title' },
  access: { read: () => true, create: staff, update: staff, delete: staff },
  hooks: { afterChange: [refresh], afterDelete: [refresh] },
  fields: [
    text('title'),
    { name: 'description', type: 'textarea', required: true },
    { name: 'image', type: 'upload', relationTo: 'media' },
    { name: 'featured', type: 'checkbox' },
    { name: 'minutes', type: 'number', min: 1, required: true },
    { name: 'difficulty', type: 'select', options: ['Easy', 'Medium'], required: true },
    text('cuisine'), text('tags'), text('equipment'),
    { name: 'ingredients', type: 'array', minRows: 1, required: true, fields: [
      text('name'), { name: 'amount', type: 'number', min: 0, required: true }, text('unit'),
      { name: 'swap', type: 'text' }, { name: 'omit', type: 'checkbox' },
    ] },
    { name: 'steps', type: 'array', minRows: 1, required: true, fields: [
      text('title'), { name: 'instruction', type: 'textarea', required: true }, text('cue'), text('heat'),
      { name: 'minutes', type: 'number', min: 0, required: true }, { name: 'waiting', type: 'text' },
    ] },
  ],
}
