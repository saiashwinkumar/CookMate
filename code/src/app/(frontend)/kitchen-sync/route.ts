import { appAuth } from '@/lib/app-auth'
import { cleanKitchen } from '@/lib/kitchen'

const respond = (data: unknown, status = 200) => Response.json(data, { status, headers: { 'Cache-Control': 'private, no-store' } })
export async function GET() {
  const user = await appAuth.current()
  return respond(user ? { email: user.email, kitchen: user.kitchen ? cleanKitchen(user.kitchen) : null } : { email: null })
}
export async function POST(request: Request) {
  const origin = request.headers.get('origin')
  const host = request.headers.get('x-forwarded-host') ?? request.headers.get('host')
  if (origin && origin !== process.env.FIGMA_PUBLIC_URL && origin !== process.env.NEXT_PUBLIC_SITE_URL && new URL(origin).host !== host) return respond({ error: 'Request origin could not be verified.' }, 403)
  try {
    const raw = await request.text()
    if (raw.length > 300000) return respond({ error: 'Kitchen data is too large.' }, 413)
    const body = JSON.parse(raw)
    if (body.action === 'logout') { await appAuth.logout(); return respond({ email: null }) }
    if (body.action === 'login' || body.action === 'signup') {
      const { email, password } = body
      if (typeof email !== 'string' || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254 || typeof password !== 'string' || password.length > 128 || password.length < 8) return respond({ error: 'Enter a valid email and a password of at least 8 characters.' }, 400)
      const user = await appAuth.login(email.trim().toLowerCase(), password, body.action === 'signup')
      return respond({ email: user.email, kitchen: user.kitchen ? cleanKitchen(user.kitchen) : null })
    }
    if (body.action !== 'save' || !body.kitchen || typeof body.kitchen !== 'object') return respond({ error: 'Invalid kitchen data.' }, 400)
    const user = await appAuth.current()
    if (!user) return respond({ error: 'Sign in to sync your kitchen.' }, 401)
    const [{ getPayload }, { default: config }] = await Promise.all([import('payload'), import('@payload-config')])
    const payload = await getPayload({ config })
    const kitchen = cleanKitchen(body.kitchen)
    await payload.update({ collection: 'users', id: user.id, data: { kitchen }, overrideAccess: false, user })
    return respond({ ok: true })
  } catch {
    return respond({ error: 'Could not complete that request. Check your details and try again.' }, 400)
  }
}
