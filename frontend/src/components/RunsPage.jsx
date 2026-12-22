import { Fragment, useCallback, useEffect, useState } from 'react'
import { Download, History, MapPinned, RefreshCw, Trash2, Users } from 'lucide-react'
import { api } from '../lib/api'

const STATUS_STYLE = {
  running: 'text-emerald-400 border-emerald-400/30 bg-emerald-400/10',
  finished: 'text-cyan-300 border-cyan-300/30 bg-cyan-300/10',
  stopped: 'text-gray-300 border-white/20 bg-white/5',
  interrupted: 'text-amber-300 border-amber-300/30 bg-amber-300/10',
}

const iconBtn = 'p-1.5 rounded-md bg-white/5 hover:bg-white/15 border border-white/10 disabled:opacity-30 disabled:cursor-not-allowed'

function fmtDate(iso) {
  if (!iso) return '-'
  return new Date(iso).toLocaleString(undefined, { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })
}

function fmtDuration(s) {
  if (s === undefined || s === null) return '-'
  if (s < 60) return `${Math.round(s)} s`
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`
}

export default function RunsPage({ onMessage, sourceActive }) {
  const [runs, setRuns] = useState(null)
  const [current, setCurrent] = useState(null)
  const [open, setOpen] = useState(null) // run id whose detections are shown
  const [detections, setDetections] = useState([])

  const refresh = useCallback(() => {
    api.runs()
      .then((r) => { setRuns(r.runs); setCurrent(r.current_run) })
      .catch((e) => onMessage({ kind: 'error', text: e.message }))
  }, [onMessage])

  useEffect(() => {
    refresh()
    const t = setInterval(refresh, 5000) // the running run's numbers update every few seconds
    return () => clearInterval(t)
  }, [refresh])

  const toggleDetections = (id) => {
    if (open === id) return setOpen(null)
    setOpen(id)
    setDetections([])
    api.runDetections(id).then((r) => setDetections(r.detections)).catch((e) => onMessage({ kind: 'error', text: e.message }))
  }

  const loadMap = (id) =>
    api.loadMap(id)
      .then((r) => onMessage({ kind: 'ok', text: r.message }))
      .catch((e) => onMessage({ kind: 'error', text: e.message }))

  const remove = (id) => {
    if (!window.confirm(`Delete run ${id} with its saved map and trajectory? This cannot be undone.`)) return
    api.deleteRun(id)
      .then(() => { onMessage({ kind: 'ok', text: `Run ${id} deleted` }); refresh() })
      .catch((e) => onMessage({ kind: 'error', text: e.message }))
  }

  return (
    <div className="glass-panel p-5">
      <div className="flex items-center justify-between mb-4">
        <h2 className="text-sm font-semibold tracking-wide flex items-center gap-2 text-gray-200">
          <History className="w-4 h-4 text-indigo-400" /> RUN HISTORY
        </h2>
        <button className="flex items-center gap-2 px-3 py-1.5 bg-white/5 hover:bg-white/10 border border-white/10 rounded-lg text-xs" onClick={refresh}>
          <RefreshCw className="w-3.5 h-3.5" /> Refresh
        </button>
      </div>
      <p className="text-xs text-gray-400 mb-4">
        Every Start creates a run; Stop, a new source or the end of a video saves it with its map.
        <b className="text-gray-300"> Load map</b> puts a saved map into the running SLAM: start the same camera first,
        then point it at a place from that map and it finds itself again.
      </p>

      {runs === null ? (
        <p className="text-gray-500 text-sm">Loading...</p>
      ) : runs.length === 0 ? (
        <p className="text-gray-500 text-sm">No runs yet. Start a camera, video or dataset on the Live page.</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-xs font-mono">
            <thead>
              <tr className="text-left text-gray-400 border-b border-white/10">
                {['#', 'Started', 'Source', 'Duration', 'Status', 'Frames', 'Tracked', 'KFs', 'Points', 'Loops', 'People', 'ATE', ''].map((h) => (
                  <th key={h} className="py-2 pr-3 font-semibold">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <Fragment key={r.id}>
                  <tr className="border-b border-white/5 hover:bg-white/5">
                    <td className="py-2 pr-3 text-gray-400">{r.id}</td>
                    <td className="py-2 pr-3">{fmtDate(r.started_at)}</td>
                    <td className="py-2 pr-3 max-w-[220px] truncate" title={`${r.source_type}: ${r.source_name} (${r.camera_profile})`}>
                      <span className="text-indigo-300">{r.source_type}</span> {r.source_name}
                      {r.loaded_map_from ? <span className="text-yellow-400" title="a saved map was loaded"> ↺{r.loaded_map_from}</span> : null}
                    </td>
                    <td className="py-2 pr-3">{r.id === current ? 'running' : fmtDuration(r.duration_s)}</td>
                    <td className="py-2 pr-3">
                      <span className={`px-2 py-0.5 rounded border ${STATUS_STYLE[r.status] || ''}`}>{r.status}</span>
                    </td>
                    <td className="py-2 pr-3">{r.frames}</td>
                    <td className="py-2 pr-3">{r.tracked_ratio === null ? '-' : `${Math.round(r.tracked_ratio * 100)}%`}</td>
                    <td className="py-2 pr-3">{r.keyframes}</td>
                    <td className="py-2 pr-3">{r.map_points}</td>
                    <td className="py-2 pr-3">{r.loops_closed}</td>
                    <td className="py-2 pr-3">{r.detections}</td>
                    <td className="py-2 pr-3">{r.ate_rmse_m === null ? '-' : `${(r.ate_rmse_m * 100).toFixed(2)} cm`}</td>
                    <td className="py-2 flex gap-1.5 justify-end">
                      <button className={iconBtn} disabled={!r.map_file || !sourceActive} onClick={() => loadMap(r.id)}
                              title={!r.map_file ? 'no saved map' : sourceActive ? 'Load this map into the running SLAM' : 'Start a source first'}>
                        <MapPinned className="w-3.5 h-3.5 text-yellow-400" />
                      </button>
                      <button className={iconBtn} disabled={!r.detections} onClick={() => toggleDetections(r.id)} title="Show detections">
                        <Users className="w-3.5 h-3.5 text-cyan-300" />
                      </button>
                      <a className={`${iconBtn} ${r.trajectory_file ? '' : 'pointer-events-none opacity-30'}`} href={api.runTrajectoryUrl(r.id)}
                         title="Download the trajectory (TUM format)">
                        <Download className="w-3.5 h-3.5 text-indigo-300" />
                      </a>
                      <button className={iconBtn} disabled={r.id === current} onClick={() => remove(r.id)} title="Delete run, map and trajectory">
                        <Trash2 className="w-3.5 h-3.5 text-rose-400" />
                      </button>
                    </td>
                  </tr>
                  {open === r.id && (
                    <tr className="bg-black/30">
                      <td colSpan={13} className="p-3">
                        {detections.length === 0 ? (
                          <span className="text-gray-500">Loading detections...</span>
                        ) : (
                          <div className="max-h-56 overflow-y-auto">
                            {detections.map((d) => (
                              <div key={d.id} className="flex gap-4 text-gray-300">
                                <span className="w-20">t {d.timestamp.toFixed(1)} s</span>
                                <span className="w-28">#{d.track_id ?? '?'} {d.label}</span>
                                <span className="w-16">{d.confidence.toFixed(2)}</span>
                                <span>{d.world ? `at (${d.world[0]}, ${d.world[2]})` : 'not placed in map'}</span>
                              </div>
                            ))}
                          </div>
                        )}
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
