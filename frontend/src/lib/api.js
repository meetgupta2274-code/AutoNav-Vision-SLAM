// Base URL of the backend. Empty = same origin (Vite proxy in dev, nginx in Docker).
export const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

export function wsUrl(path) {
  if (API_BASE) return API_BASE.replace(/^http/, 'ws') + path
  const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${window.location.host}${path}`
}

async function request(method, path, body) {
  const opts = { method, headers: {} }
  if (body instanceof FormData) {
    opts.body = body
  } else if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json'
    opts.body = JSON.stringify(body)
  }
  const res = await fetch(`${API_BASE}${path}`, opts)
  const text = await res.text()
  let data = null
  try { data = text ? JSON.parse(text) : null } catch { data = text }
  if (!res.ok) {
    const detail = data && typeof data === 'object' && data.detail ? data.detail : text
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return data
}

export const api = {
  health: () => request('GET', '/api/health'),
  cameras: () => request('GET', '/api/cameras'),
  datasets: () => request('GET', '/api/datasets'),
  setSource: (src) => request('POST', '/api/source', src),
  upload: (file, camera) => {
    const form = new FormData()
    form.append('file', file)
    return request('POST', `/api/upload?camera=${encodeURIComponent(camera)}`, form)
  },
  reset: () => request('POST', '/api/slam/reset'),
  stop: () => request('POST', '/api/stop'),
  devices: () => request('GET', '/api/devices'),
  runs: (limit = 100) => request('GET', `/api/runs?limit=${limit}`),
  runDetections: (id) => request('GET', `/api/runs/${id}/detections`),
  loadMap: (id) => request('POST', `/api/runs/${id}/load_map`),
  deleteRun: (id) => request('DELETE', `/api/runs/${id}`),
  runTrajectoryUrl: (id) => `${API_BASE}/api/runs/${id}/trajectory`,
  setGoal: (x, z) => request('POST', '/api/navigation/goal', { x, z }),
  clearGoal: () => request('DELETE', '/api/navigation/goal'),
  videoUrl: () => `${API_BASE}/api/video_feed`,
  trajectoryUrl: () => `${API_BASE}/api/trajectory`,
}
