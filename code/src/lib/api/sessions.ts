import { requestSession, SessionError } from './client'
import type { Session } from './types'

export const readSession = (id: string, revision?: number) =>
  requestSession(
    '/' + encodeURIComponent(id) + (revision === undefined ? '' : '?revision=' + revision),
  )
export const createSession = (key: string, source?: { session_id: string; revision: number }) =>
  requestSession('', {
    method: 'POST',
    headers: { 'Idempotency-Key': key, 'Content-Type': 'application/json' },
    body: source ? JSON.stringify(source) : undefined,
  })
export async function sendEvent(
  session: Session,
  event: string,
  payload: Record<string, unknown> = {},
) {
  const init = {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Idempotency-Key': crypto.randomUUID(),
      'X-Expected-Revision': String(session.revision),
    },
    body: JSON.stringify({ event, payload }),
  }
  const path = '/' + encodeURIComponent(session.session_id) + '/events'
  try {
    return await requestSession(path, init)
  } catch (err) {
    if (err instanceof SessionError && err.status < 500) throw err
    return await requestSession(path, init)
  }
}
