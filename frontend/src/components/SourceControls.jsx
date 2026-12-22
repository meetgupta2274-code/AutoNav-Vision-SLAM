import { useCallback, useEffect, useRef, useState } from 'react'
import { Camera, Database, Download, Play, RefreshCw, RotateCcw, Smartphone, Sparkles, Square, UploadCloud } from 'lucide-react'
import { api } from '../lib/api'

const TYPES = [
  { id: 'synthetic', label: 'Demo room', icon: Sparkles, camera: 'synthetic' },
  { id: 'webcam', label: 'Webcam', icon: Camera, camera: 'webcam_default' },
  { id: 'ip', label: 'Phone', icon: Smartphone, camera: 'webcam_default' },
  { id: 'dataset', label: 'Dataset', icon: Database, camera: 'tum_fr1' },
]

const btn = 'flex items-center gap-2 px-3 py-2 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-sm transition-all active:scale-95 disabled:opacity-40'
const select = 'bg-[#111827] border border-white/10 rounded-lg px-2 py-2 text-sm'
const PHONE_URL_KEY = 'autonav.phoneUrl'

export default function SourceControls({ onMessage, running }) {
  const [type, setType] = useState('synthetic')
  const [cameras, setCameras] = useState([])
  const [camera, setCamera] = useState('synthetic')
  const [datasets, setDatasets] = useState([])
  const [dataset, setDataset] = useState('')
  const [webcams, setWebcams] = useState(null) // null = not scanned yet
  const [webcamIndex, setWebcamIndex] = useState(0)
  const [phoneUrl, setPhoneUrl] = useState(() => localStorage.getItem(PHONE_URL_KEY) || '')
  const [busy, setBusy] = useState(false)
  const fileRef = useRef(null)

  useEffect(() => {
    api.cameras().then((r) => setCameras(r.cameras)).catch(() => {})
    api.datasets().then((r) => {
      setDatasets(r.items)
      if (r.items.length) setDataset(JSON.stringify(r.items[0]))
    }).catch(() => {})
  }, [])

  const scanWebcams = useCallback(() => {
    setWebcams(null)
    api.devices()
      .then((r) => {
        setWebcams(r.webcams)
        if (r.webcams.length && !r.webcams.some((w) => w.index === Number(webcamIndex))) setWebcamIndex(r.webcams[0].index)
      })
      .catch(() => setWebcams([]))
  }, [webcamIndex])

  const run = async (fn, okText) => {
    setBusy(true)
    try {
      await fn()
      onMessage({ kind: 'ok', text: okText })
    } catch (e) {
      onMessage({ kind: 'error', text: e.message })
    } finally {
      setBusy(false)
    }
  }

  const chooseType = (t) => {
    setType(t.id)
    setCamera(t.camera)
    if (t.id === 'webcam' && webcams === null) scanWebcams()
  }

  const apply = () => {
    if (type === 'dataset') {
      if (!dataset) return onMessage({ kind: 'error', text: 'No dataset found in backend/data (see README)' })
      const item = JSON.parse(dataset)
      return run(() => api.setSource({ type: item.type, path: item.path, camera }), `Playing ${item.path}`)
    }
    if (type === 'ip') {
      if (!phoneUrl.trim()) return onMessage({ kind: 'error', text: 'Enter the address shown in the IP Webcam app, e.g. http://192.168.1.5:8080' })
      localStorage.setItem(PHONE_URL_KEY, phoneUrl.trim())
      return run(() => api.setSource({ type: 'ip', url: phoneUrl.trim(), camera }), 'Connecting to the phone camera...')
    }
    const src = type === 'webcam' ? { type, index: Number(webcamIndex), camera } : { type, camera }
    return run(() => api.setSource(src), `Switched to ${type === 'webcam' ? `camera ${webcamIndex}` : type}`)
  }

  const upload = (e) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    run(() => api.upload(file, camera === 'synthetic' ? 'webcam_default' : camera), `Uploaded ${file.name}`)
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      <div className="flex rounded-lg border border-white/10 overflow-hidden">
        {TYPES.map((t) => (
          <button key={t.id} onClick={() => chooseType(t)}
                  className={`flex items-center gap-1.5 px-3 py-2 text-sm ${type === t.id ? 'bg-indigo-500/30 text-white' : 'bg-white/5 text-gray-300 hover:bg-white/10'}`}>
            <t.icon className="w-4 h-4" /> {t.label}
          </button>
        ))}
      </div>

      {type === 'webcam' && (
        <div className="flex items-center gap-1">
          <select value={webcamIndex} onChange={(e) => setWebcamIndex(Number(e.target.value))} className={select} title="Camera on this computer">
            {webcams === null && <option value={webcamIndex}>searching cameras...</option>}
            {webcams !== null && webcams.length === 0 && <option value={0}>no camera found</option>}
            {(webcams || []).map((w) => (
              <option key={w.index} value={w.index}>
                {w.name}{w.width ? ` (${w.width}x${w.height})` : ''}{w.in_use ? ' - in use' : ''}
              </option>
            ))}
          </select>
          <button className={`${btn} px-2`} onClick={scanWebcams} title="Search for cameras again (e.g. after plugging in a USB camera)">
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      )}
      {type === 'ip' && (
        <input value={phoneUrl} onChange={(e) => setPhoneUrl(e.target.value)} placeholder="http://192.168.1.5:8080"
               className={`${select} w-56`} title="Address shown in the phone's IP Webcam app (same Wi-Fi)" />
      )}
      {type === 'dataset' && (
        <select value={dataset} onChange={(e) => setDataset(e.target.value)} className={`${select} max-w-[220px]`}>
          {datasets.length === 0 && <option value="">no datasets in backend/data</option>}
          {datasets.map((d) => (
            <option key={d.path} value={JSON.stringify(d)}>{d.path}</option>
          ))}
        </select>
      )}
      <select value={camera} onChange={(e) => setCamera(e.target.value)} className={select} title="Camera calibration profile">
        {cameras.map((c) => <option key={c} value={c}>{c}</option>)}
      </select>
      <button className={btn} onClick={apply} disabled={busy}><Play className="w-4 h-4 text-emerald-400" /> Start</button>
      <button className={btn} onClick={() => run(api.stop, 'Stopped - the run and its map were saved (see Runs)')} disabled={busy || !running}
              title="Stop processing and turn the camera off; the map stays on screen and is saved">
        <Square className="w-4 h-4 text-rose-400" /> Stop
      </button>

      <label className={`${btn} cursor-pointer`} title="Upload a video (uses the selected camera profile)">
        <UploadCloud className="w-4 h-4 text-cyan-400" /> Upload
        <input ref={fileRef} type="file" accept="video/*" className="hidden" onChange={upload} disabled={busy} />
      </label>
      <button className={btn} onClick={() => run(api.reset, 'SLAM reset')} disabled={busy} title="Clear the map and start again">
        <RotateCcw className="w-4 h-4 text-amber-300" /> Reset
      </button>
      <a className={btn} href={api.trajectoryUrl()} title="Estimated trajectory in TUM format">
        <Download className="w-4 h-4 text-indigo-300" /> Trajectory
      </a>
    </div>
  )
}
