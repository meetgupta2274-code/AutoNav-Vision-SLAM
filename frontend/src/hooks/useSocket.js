import { useEffect, useRef, useState } from 'react'
import { wsUrl } from '../lib/api'

// Latest JSON message from a WebSocket, reconnecting with back-off when it drops.
export default function useSocket(path) {
  const [data, setData] = useState(null)
  const [connected, setConnected] = useState(false)
  const retry = useRef(0)

  useEffect(() => {
    let ws
    let timer
    let closed = false

    const connect = () => {
      ws = new WebSocket(wsUrl(path))
      ws.onopen = () => { retry.current = 0; setConnected(true) }
      ws.onmessage = (e) => {
        try { setData(JSON.parse(e.data)) } catch { /* ignore malformed frames */ }
      }
      ws.onclose = () => {
        setConnected(false)
        if (closed) return
        const delay = Math.min(5000, 500 * 2 ** retry.current++)
        timer = setTimeout(connect, delay)
      }
      ws.onerror = () => ws.close()
    }
    connect()
    return () => { closed = true; clearTimeout(timer); ws && ws.close() }
  }, [path])

  return { data, connected }
}
