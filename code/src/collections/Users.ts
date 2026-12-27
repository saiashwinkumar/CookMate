import type { Access, CollectionConfig } from 'payload'
import { cleanKitchen } from '../lib/kitchen'

const self: Access = ({ req }) => req.user?.collection === 'users' ? { id: { equals: req.user.id } } : false
export const Users: CollectionConfig = {
  slug: 'users',
  auth: { tokenExpiration: 60 * 60 * 24 * 7 },
  admin: { hidden: true },
  access: { create: () => true, read: self, update: self, delete: () => false, admin: () => false },
  fields: [{ name: 'kitchen', type: 'json', access: { create: () => false }, hooks: {
    beforeValidate: [({ value }) => value == null ? value : cleanKitchen(value)],
  } }],
}
