import { Activity, Crosshair, Gauge, Layers, MapPin, Navigation, RefreshCcw, Users, Waypoints } from 'lucide-react'

const STATE_STYLE = {
  OK: 'text-emerald-400 bg-emerald-400/10 border-emerald-400/30',
  LOST: 'text-rose-400 bg-rose-400/10 border-rose-400/30',
  NOT_INITIALIZED: 'text-amber-300 bg-amber-300/10 border-amber-300/30',
  STOPPED: 'text-gray-300 bg-white/5 border-white/20',
}

const STATE_HELP = {
  OK: 'Camera pose is being tracked against the map.',
  LOST: 'Tracking lost - move back to a place seen before to relocalise.',
  NOT_INITIALIZED: 'Move the camera sideways (not just rotate) to build the first map.',
  STOPPED: 'Stopped. The map below is the last one; it was saved with the run (see Runs).',
}

function Metric({ icon: Icon, label, value, color }) {
  return (
    <div className="bg-white/5 p-3 rounded-xl border border-white/5">
      <div className="flex items-center gap-2 mb-1">
        <Icon className={`w-4 h-4 ${color}`} />
        <span className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider">{label}</span>
      </div>
      <div className="text-xl font-bold tracking-tight font-mono">{value}</div>
    </div>
  )
}

const fmt = (v, d = 2) => (v === null || v === undefined ? '-' : Number(v).toFixed(d))

export default function Telemetry({ data }) {
  const slam = data?.slam || {}
  const nav = data?.navigation || {}
  const perception = data?.perception || {}
  const state = data?.stopped ? 'STOPPED' : slam.state || 'NOT_INITIALIZED'
  const pos = slam.position
  const ypr = slam.orientation_ypr_deg

  return (
    <div className="glass-panel p-5 h-full flex flex-col gap-4 overflow-y-auto">
      <div>
        <div className="flex items-center justify-between mb-2">
          <h3 className="text-sm font-semibold text-gray-300 tracking-wide">SLAM STATUS</h3>
          <span className={`text-xs font-mono px-2 py-1 rounded border ${STATE_STYLE[state] || ''}`}>{state}</span>
        </div>
        <p className="text-xs text-gray-400">{STATE_HELP[state]}</p>
        {data?.error && <p className="text-xs text-rose-400 mt-2">{data.error}</p>}
        {data?.camera && !data.camera.calibrated && (
          <p className="text-xs text-amber-300 mt-2">Camera profile "{data.camera.name}" is not calibrated: pose and scale are approximate.</p>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3">
        <Metric icon={Gauge} label="FPS" value={fmt(data?.fps, 1)} color="text-emerald-400" />
        <Metric icon={Activity} label="Frame ms" value={fmt(data?.process_ms, 0)} color="text-cyan-400" />
        <Metric icon={Crosshair} label="Tracked" value={`${slam.tracked ?? 0}/${slam.keypoints ?? 0}`} color="text-indigo-400" />
        <Metric icon={Layers} label="Map / KFs" value={`${slam.map_points ?? 0} / ${slam.keyframes ?? 0}`} color="text-purple-400" />
      </div>

      <div className="bg-white/5 rounded-xl border border-white/5 p-3 font-mono text-xs space-y-1">
        <div className="flex items-center gap-2 text-gray-400 mb-1"><MapPin className="w-4 h-4 text-emerald-400" /> CAMERA POSE (map units)</div>
        <div>x {fmt(pos?.[0], 3)} · y {fmt(pos?.[1], 3)} · z {fmt(pos?.[2], 3)}</div>
        <div>yaw {fmt(ypr?.[0], 1)}° · pitch {fmt(ypr?.[1], 1)}° · roll {fmt(ypr?.[2], 1)}°</div>
        <div className="text-gray-400">travelled {fmt(slam.distance_travelled, 2)} · resets {slam.resets ?? 0}</div>
      </div>

      <div className="bg-white/5 rounded-xl border border-white/5 p-3 font-mono text-xs space-y-1">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-2 text-gray-400"><RefreshCcw className="w-4 h-4 text-yellow-400" /> LOOP CLOSING</span>
          <span className={slam.loops_closed ? 'text-yellow-400' : 'text-gray-400'}>
            {slam.loop_closing === false ? 'off' : `${slam.loops_closed ?? 0} closed`}
          </span>
        </div>
        {slam.last_loop ? (
          <div className="text-gray-300">
            last: KF {slam.last_loop.keyframe_id} ↔ KF {slam.last_loop.loop_keyframe_id} · scale {fmt(slam.last_loop.scale, 3)} · moved {fmt(slam.last_loop.translation, 3)}
          </div>
        ) : (
          <div className="text-gray-500">Revisit a place seen earlier to remove drift.</div>
        )}
      </div>

      <div className="bg-white/5 rounded-xl border border-white/5 p-3 text-xs">
        <div className="flex items-center justify-between mb-2">
          <span className="flex items-center gap-2 text-gray-400 font-mono"><Navigation className="w-4 h-4 text-orange-400" /> NAVIGATION</span>
          <span className={`font-mono ${nav.status === 'PATH_FOUND' ? 'text-orange-400' : 'text-gray-400'}`}>{nav.status || '-'}</span>
        </div>
        <div className="font-mono text-gray-300 space-y-1">
          <div>goal: {nav.goal ? `(${fmt(nav.goal[0])}, ${fmt(nav.goal[1])}) · ${nav.goal_source}` : 'none - click the occupancy map'}</div>
          <div className="flex items-center gap-2"><Waypoints className="w-3 h-3" /> path length {fmt(nav.path_length)}</div>
        </div>
      </div>

      <div className="bg-white/5 rounded-xl border border-white/5 p-3 text-xs flex-grow min-h-[100px]">
        <div className="flex items-center justify-between mb-2">
          <span className="flex items-center gap-2 text-gray-400 font-mono"><Users className="w-4 h-4 text-yellow-400" /> DETECTIONS</span>
          <span className="font-mono text-gray-400">{perception.enabled ? `${perception.count ?? 0} found` : 'YOLO off'}</span>
        </div>
        {perception.error && <p className="text-amber-300 mb-2">{perception.error}</p>}
        <ul className="space-y-1 font-mono">
          {(nav.targets && nav.targets.length ? nav.targets : perception.detections || []).map((d, i) => (
            <li key={i} className={`flex justify-between ${d.id === nav.target_id ? 'text-orange-400' : 'text-gray-300'}`}>
              <span>#{d.id ?? '?'} {d.label} {fmt(d.confidence)}</span>
              <span>{d.world ? `dist ${fmt(d.distance)} · score ${fmt(d.score)}` : 'not localised'}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}
