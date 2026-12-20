import { useState } from 'react'

export default function VideoFeed({ src, source }) {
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
            {source.type}{source.path ? ` · ${source.path}` : ''}{source.finished ? ' · finished' : ''}
          </div>
        )}
      </div>

      <div className="flex-grow flex items-center justify-center bg-black/50 min-h-[300px]">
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
