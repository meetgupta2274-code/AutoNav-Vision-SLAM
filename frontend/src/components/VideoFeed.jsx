import { useState } from 'react'

export default function VideoFeed({ src, source, stopped }) {
  const [failed, setFailed] = useState(false)

  return (
    <div className="glass-panel overflow-hidden relative flex flex-col h-full w-full">
      <div className="px-4 py-3 flex justify-between items-center border-b border-white/10">
        <h2 className="text-sm font-semibold tracking-wide flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${failed ? 'bg-rose-500' : 'bg-emerald-500 animate-pulse'}`}></span>
          CAMERA · ORB FEATURES · DETECTIONS
        </h2>
        {source && (
          <div className="text-xs font-mono bg-black/40 px-3 py-1 rounded border border-white/10">
            {source.type}{source.path ? ` · ${source.path}` : ''}{source.url ? ` · ${source.url}` : ''}{source.type === 'webcam' ? ` · camera ${source.index}` : ''}{source.connected === false ? ' · reconnecting...' : ''}{source.finished ? ' · finished' : ''}
          </div>
        )}
      </div>

      <div className="flex-grow flex items-center justify-center bg-black/50 min-h-[300px] relative">
        {stopped && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-black/60 text-center">
            <div>
              <div className="text-lg font-semibold text-gray-200">Stopped</div>
              <div className="text-xs text-gray-400 mt-1">Camera off. The map is kept and saved - see Runs. Press Start to continue.</div>
            </div>
          </div>
        )}
        {failed ? (
          <div className="text-gray-400 text-sm text-center p-6">
            No video from the backend.<br />Is it running on port 8000?
            <button className="block mx-auto mt-3 px-3 py-1 rounded bg-white/10 hover:bg-white/20" onClick={() => setFailed(false)}>Retry</button>
          </div>
        ) : (
          <img key={src} src={src} alt="Processed camera stream" className="w-full h-full object-contain"
               onError={() => setFailed(true)} onLoad={() => setFailed(false)} />
        )}
      </div>
    </div>
  )
}
