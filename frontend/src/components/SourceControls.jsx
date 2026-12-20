import { useEffect, useRef, useState } from 'react'
import { Camera, Database, Download, Play, RotateCcw, Sparkles, UploadCloud } from 'lucide-react'
import { api } from '../lib/api'

const TYPES = [
  { id: 'synthetic', label: 'Demo room', icon: Sparkles, camera: 'synthetic' },
  { id: 'webcam', label: 'Webcam', icon: Camera, camera: 'webcam_default' },
  { id: 'dataset', label: 'Dataset', icon: Database, camera: 'tum_fr1' },
]

const btn = 'flex items-center gap-2 px-3 py-2 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-sm transition-all active:scale-95 disabled:opacity-40'
const select = 'bg-[#111827] border border-white/10 rounded-lg px-2 py-2 text-sm'

export default function SourceControls({ onMessage }) {
  const [type, setType] = useState('synthetic')
  const [cameras, setCameras] = useState([])
  const [camera, setCamera] = useState('synthetic')
  const [datasets, setDatasets] = useState([])
  const [dataset, setDataset] = useState('')
  const [webcamIndex, setWebcamIndex] = useState(0)
  const [busy, setBusy] = useState(false)
  const fileRef = useRef(null)

  useEffect(() => {
    api.cameras().then((r) => setCameras(r.cameras)).catch(() => {})
    api.datasets().then((r) => {
      setDatasets(r.items)
      if (r.items.length) setDataset(JSON.stringify(r.items[0]))
    }).catch(() => {})
  }, [])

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
  }

  const apply = () => {
    if (type === 'dataset') {
      if (!dataset) return onMessage({ kind: 'error', text: 'No dataset found in backend/data (see README)' })
      const item = JSON.parse(dataset)
      return run(() => api.setSource({ type: item.type, path: item.path, camera }), `Playing ${item.path}`)
    }
    const src = type === 'webcam' ? { type, index: Number(webcamIndex), camera } : { type, camera }
    return run(() => api.setSource(src), `Switched to ${type}`)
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
        <input type="number" min="0" value={webcamIndex} onChange={(e) => setWebcamIndex(e.target.value)}
               className={`${select} w-16`} title="Webcam index" />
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
