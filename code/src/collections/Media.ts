import type { CollectionConfig } from 'payload'

import { createFolderField, createTagField } from 'payload'
import { revalidatePath } from 'next/cache'

function refreshRecipes() {
  try { revalidatePath('/') } catch {}
}

export const Media: CollectionConfig = {
  slug: 'media',
  access: {
    read: () => true,
  },
  hooks: { afterChange: [refreshRecipes], afterDelete: [refreshRecipes] },
  fields: [
    {
      name: 'alt',
      type: 'text',
      required: true,
    },
    createFolderField({ relationTo: 'folders' }),
    createTagField({ relationTo: 'tags' }),
  ],
  upload: true,
}
