import { cookies } from 'next/headers'
async function appPayload() {
  const [{ getPayload }, { default: config }] = await Promise.all([import('payload'), import('@payload-config')])
  return getPayload({ config })
}

export function createAppAuth(collection: 'users') {
  const name = 'app-session'
  return {
    async current() {
      const token = (await cookies()).get(name)?.value
      if (!token) return null
      const payload = await appPayload()
      const { user } = await payload.auth({ headers: new Headers({ Authorization: `JWT ${token}` }) })
      return user?.collection === collection ? user : null
    },
    async login(email: string, password: string, signup: boolean) {
      const payload = await appPayload()
      if (signup) await payload.create({ collection, data: { email, password }, overrideAccess: false })
      const result = await payload.login({ collection, data: { email, password }, overrideAccess: false })
      if (!result.token || !result.user) throw new Error('Sign-in unavailable')
      ;(await cookies()).set(name, result.token, { httpOnly: true, sameSite: 'lax', secure: process.env.NODE_ENV === 'production', path: '/', maxAge: 604800 })
      return result.user
    },
    async logout() { (await cookies()).delete(name) },
  }
}
export const appAuth = createAppAuth('users')
