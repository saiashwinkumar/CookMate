import { randomUUID, createHmac, timingSafeEqual } from 'node:crypto'
import { NextRequest, NextResponse } from 'next/server'

type Context = { params: Promise<{ path: string[] }> }
const guestCookie = 'cookmate-guest-id'

async function forward(request: NextRequest, context: Context) {
  const path = (await context.params).path.join('/')
  const failure = (detail: string, status: number) => NextResponse.json({ detail }, { status })
  if (!/^(health|library|recipes|sessions(?:\/[a-f0-9]{32}(?:\/events)?)?)$/.test(path))
    return failure('Unknown endpoint.', 404)
  const origin = request.headers.get('origin')
  if (request.method === 'POST' && origin) {
    const host = request.headers.get('host')
    const sameOrigin = host && origin === request.nextUrl.protocol + '//' + host
    if (
      !sameOrigin &&
      ![
        request.nextUrl.origin,
        process.env.FIGMA_PUBLIC_URL,
        process.env.NEXT_PUBLIC_SITE_URL,
      ].includes(origin)
    )
      return failure('Request origin could not be verified.', 403)
  }
  const secret = process.env.COOKMATE_PROXY_SECRET
  if (!secret || secret.length < 32) return failure('CookMate service is not configured.', 503)
  const headers = new Headers({
    'Content-Type': 'application/json',
    Authorization: 'Bearer ' + secret,
  })
  let newCookie: string | undefined
  try {
    const user = request.cookies.has('app-session')
      ? await (await import('@/lib/app-auth')).appAuth.current()
      : null
    if (user) headers.set('X-CookMate-Owner', 'user/' + user.id)
    else {
      const sign = (id: string) =>
        createHmac('sha256', secret)
          .update('guest/' + id)
          .digest('hex')
      const token = request.cookies.get(guestCookie)?.value ?? ''
      let [id, signature] = token.split('.')
      if (
        !/^[a-f0-9-]{36}\.[a-f0-9]{64}$/.test(token) ||
        !timingSafeEqual(Buffer.from(signature), Buffer.from(sign(id)))
      ) {
        id = randomUUID()
        newCookie = id + '.' + sign(id)
      }
      headers.set('X-CookMate-Owner', 'guest/' + id)
    }
    for (const name of ['Idempotency-Key', 'X-Expected-Revision']) {
      const value = request.headers.get(name)
      if (value) headers.set(name, value)
    }
    const root = process.env.COOKMATE_API_URL ?? 'http://127.0.0.1:8000'
    const upstream = await fetch(root + '/api/cookmate/' + path + request.nextUrl.search, {
      method: request.method,
      headers,
      cache: 'no-store',
      redirect: 'error',
      body: request.method === 'POST' ? await request.text() : undefined,
      signal: AbortSignal.timeout(300000),
    })
    const result = new NextResponse(upstream.body, {
      status: upstream.status,
      headers: {
        'Content-Type': 'application/json',
        'Cache-Control': 'private, no-store',
        'X-Request-ID': upstream.headers.get('X-Request-ID') ?? '',
      },
    })
    if (newCookie)
      result.cookies.set(guestCookie, newCookie, {
        path: '/',
        httpOnly: true,
        sameSite: 'lax',
        secure: process.env.NODE_ENV === 'production',
        maxAge: 60 * 60 * 24 * 365,
      })
    return result
  } catch {
    return failure('CookMate is unavailable. Please retry.', 503)
  }
}

export { forward as GET, forward as POST }
