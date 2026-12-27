'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { createSession, readSession, sendEvent } from '@/lib/api/sessions'
import { SessionError } from '@/lib/api/client'
import type { Session } from '@/lib/api/types'

export function useCookMateSession(identity: string | null) {
  const [session, setSession] = useState<Session | null>(null)
  const [ready, setReady] = useState(false)
  const [busy, setBusy] = useState(false)
  const [notice, setNotice] = useState('')
  const current = useRef<Session | null>(null)
  const locked = useRef(false)
  const pointer = 'cookmate-session:' + (identity ?? '')

  const publish = useCallback(
    (next: Session) => {
      current.current = next
      setSession(next)
      localStorage.setItem(pointer, next.session_id)
    },
    [pointer],
  )

  useEffect(() => {
    if (identity === null) return
    let live = true
    async function initialize() {
      try {
        const id = localStorage.getItem(pointer)
        let next: Session | undefined
        if (id) {
          try {
            next = await readSession(id)
          } catch (err) {
            if (
              !(
                err instanceof SessionError &&
                (err.status === 404 ||
                  (err.status === 409 && err.message.startsWith('Recipe catalog changed')))
              )
            )
              throw err
            if (err.status === 409) sessionStorage.removeItem(pointer)
          }
        }
        if (!next) {
          // The first proxy request establishes the signed guest cookie.
          await fetch('/api/cookmate/health')
          const key = sessionStorage.getItem(pointer) ?? crypto.randomUUID()
          sessionStorage.setItem(pointer, key)
          next = await createSession(key)
          sessionStorage.removeItem(pointer)
        }
        if (live) publish(next)
      } catch (err) {
        if (live) setNotice(err instanceof Error ? err.message : 'CookMate is unavailable.')
      } finally {
        if (live) setReady(true)
      }
    }
    void initialize()
    return () => {
      live = false
    }
  }, [identity, pointer, publish])

  useEffect(() => {
    if (!session || session.phase !== 'cooking') return
    let live = true
    async function reconcile() {
      if (locked.current || !current.current) return
      const id = current.current.session_id
      try {
        const next = await readSession(id)
        if (
          live &&
          !locked.current &&
          current.current?.session_id === id &&
          next.revision >= current.current.revision
        )
          publish(next)
      } catch {
        /* Retain the last confirmed state while offline. */
      }
    }
    const timer = window.setInterval(() => {
      void reconcile()
    }, 15000)
    window.addEventListener('focus', reconcile)
    return () => {
      live = false
      window.clearInterval(timer)
      window.removeEventListener('focus', reconcile)
    }
  }, [session?.session_id, session?.phase, publish])

  const run = useCallback(
    async (work: () => Promise<void>) => {
      if (!ready || locked.current) return
      locked.current = true
      setBusy(true)
      setNotice('')
      try {
        await work()
      } catch (err) {
        if (err instanceof SessionError && err.status === 409 && current.current) {
          try {
            publish(await readSession(current.current.session_id))
          } catch {}
        }
        setNotice(err instanceof Error ? err.message : 'Could not complete that action.')
      } finally {
        locked.current = false
        setBusy(false)
      }
    },
    [publish, ready],
  )

  const submit = useCallback((name: string, payload: Record<string, unknown> = {}) => {
    if (!current.current) throw new SessionError(409, 'Start a session first.')
    return sendEvent(current.current, name, payload)
  }, [])

  return {
    session,
    ready,
    busy,
    notice,
    setNotice,
    publish,
    run,
    submit,
    read: readSession,
    create: createSession,
  }
}
