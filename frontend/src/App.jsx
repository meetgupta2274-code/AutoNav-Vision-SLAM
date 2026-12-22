import { useEffect, useState } from 'react'
import { Cpu, History, Radio } from 'lucide-react'
import VideoFeed from './components/VideoFeed'
import Telemetry from './components/Telemetry'
import MapView3D from './components/MapView3D'
import OccupancyMap from './components/OccupancyMap'
import SourceControls from './components/SourceControls'
import RunsPage from './components/RunsPage'
import useSocket from './hooks/useSocket'
import { api } from './lib/api'

export default function App() {
  const { data: telemetry, connected } = useSocket('/ws/telemetry')
  const { data: map } = useSocket('/ws/map')
  const [message, setMessage] = useState(null)
  const [page, setPage] = useState('live')
  const running = Boolean(telemetry?.source) && !telemetry?.stopped

  useEffect(() => {
    if (!message) return
    const t = setTimeout(() => setMessage(null), 4000)
    return () => clearTimeout(t)
  }, [message])

  const nav = telemetry?.navigation
  const setGoal = (x, z) =>
    api.setGoal(x, z)
      .then(() => setMessage({ kind: 'ok', text: `Goal set to (${x.toFixed(2)}, ${z.toFixed(2)})` }))
      .catch((e) => setMessage({ kind: 'error', text: e.message }))
  const clearGoal = () => api.clearGoal().catch((e) => setMessage({ kind: 'error', text: e.message }))

  return (
    <div className="min-h-screen bg-[#0B0F19] text-gray-100 flex flex-col font-sans">
      <header className="glass-panel rounded-none border-t-0 border-x-0 flex flex-wrap items-center justify-between gap-3 px-6 py-3 z-20">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg shadow-indigo-500/20">
            <Cpu className="text-white w-6 h-6" />
          </div>
          <div>
            <h1 className="text-lg font-bold bg-clip-text text-transparent bg-gradient-to-r from-gray-100 to-gray-400">
              AutoNav Vision SLAM
            </h1>
            <p className="text-[11px] text-indigo-400 font-medium tracking-wider uppercase flex items-center gap-2">
              Monocular ORB SLAM · YOLO · A*
              <span className={`inline-block w-2 h-2 rounded-full ${connected ? 'bg-emerald-400' : 'bg-rose-500'}`}
                    title={connected ? 'Connected to backend' : 'Backend not reachable'} />
            </p>
          </div>
        </div>
        <div className="flex rounded-lg border border-white/10 overflow-hidden">
          {[{ id: 'live', label: 'Live', icon: Radio }, { id: 'runs', label: 'Runs', icon: History }].map((t) => (
            <button key={t.id} onClick={() => setPage(t.id)}
                    className={`flex items-center gap-1.5 px-3 py-2 text-sm ${page === t.id ? 'bg-indigo-500/30 text-white' : 'bg-white/5 text-gray-300 hover:bg-white/10'}`}>
              <t.icon className="w-4 h-4" /> {t.label}
              {t.id === 'runs' && telemetry?.run_id ? <span className="text-[10px] text-emerald-300">#{telemetry.run_id}</span> : null}
            </button>
          ))}
        </div>
        <SourceControls onMessage={setMessage} running={running} />
      </header>

      {message && (
        <div className={`fixed top-20 right-6 z-30 px-4 py-2 rounded-lg text-sm border ${message.kind === 'error' ? 'bg-rose-500/20 border-rose-500/40 text-rose-200' : 'bg-emerald-500/20 border-emerald-500/40 text-emerald-200'}`}>
          {message.text}
        </div>
      )}

      {page === 'runs' && (
        <main className="flex-grow p-5">
          <RunsPage onMessage={setMessage} sourceActive={running} />
        </main>
      )}

      <main className={`flex-grow p-5 grid grid-cols-1 xl:grid-cols-3 gap-5 ${page === 'live' ? '' : 'hidden'}`}>
        <div className="xl:col-span-2 h-[460px]">
          <VideoFeed src={api.videoUrl()} source={telemetry?.source} stopped={telemetry?.stopped} />
        </div>
        <div className="xl:row-span-2 xl:h-[925px]">
          <Telemetry data={telemetry} />
        </div>
        <div className="xl:col-span-2 grid grid-cols-1 lg:grid-cols-2 gap-5 h-auto lg:h-[440px]">
          <MapView3D map={map} path={nav?.path} />
          <OccupancyMap grid={map?.grid} navigation={nav} position={telemetry?.slam?.position}
                        onSetGoal={setGoal} onClearGoal={clearGoal} />
        </div>
      </main>

      <div className="fixed top-[-20%] left-[-10%] w-[50%] h-[50%] rounded-full bg-indigo-600/10 blur-[120px] pointer-events-none -z-10"></div>
      <div className="fixed bottom-[-20%] right-[-10%] w-[50%] h-[50%] rounded-full bg-emerald-600/10 blur-[120px] pointer-events-none -z-10"></div>
    </div>
  )
}
