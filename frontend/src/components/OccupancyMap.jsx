import { useEffect, useMemo, useRef } from 'react'
import { Map as MapIcon, X } from 'lucide-react'

// Cell values from the backend: 0 unknown, 1 free, 2 occupied, 3 inflated (safety margin).
const CELL_COLORS = [
  [17, 24, 39],
  [30, 64, 75],
  [239, 68, 68],
  [127, 29, 29],
]

function decodeCells(b64) {
  const bin = atob(b64)
  const out = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i)
  return out
}

export default function OccupancyMap({ grid, navigation, position, onSetGoal, onClearGoal }) {
  const canvasRef = useRef(null)
  const cells = useMemo(() => (grid ? decodeCells(grid.cells_b64) : null), [grid])

  // World (x, z) <-> canvas pixel. z (forward) points up on screen.
  const geom = useMemo(() => {
    if (!grid) return null
    const W = 360
    const scale = W / Math.max(grid.cols, grid.rows)
    return {
      scale,
      width: Math.round(grid.cols * scale),
      height: Math.round(grid.rows * scale),
      toPx: (x, z) => [
        ((x - grid.origin[0]) / grid.resolution) * scale,
        (grid.rows - (z - grid.origin[1]) / grid.resolution) * scale,
      ],
      toWorld: (px, py) => [
        grid.origin[0] + (px / scale) * grid.resolution,
        grid.origin[1] + (grid.rows - py / scale) * grid.resolution,
      ],
    }
  }, [grid])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !grid || !cells || !geom) return
    const ctx = canvas.getContext('2d')
    canvas.width = geom.width
    canvas.height = geom.height

    const img = ctx.createImageData(grid.cols, grid.rows)
    for (let r = 0; r < grid.rows; r++) {
      for (let c = 0; c < grid.cols; c++) {
        const v = cells[r * grid.cols + c] || 0
        const [R, G, B] = CELL_COLORS[v] || CELL_COLORS[0]
        const i = ((grid.rows - 1 - r) * grid.cols + c) * 4 // flip so +z is up
        img.data[i] = R; img.data[i + 1] = G; img.data[i + 2] = B; img.data[i + 3] = 255
      }
    }
    const off = document.createElement('canvas')
    off.width = grid.cols
    off.height = grid.rows
    off.getContext('2d').putImageData(img, 0, 0)
    ctx.imageSmoothingEnabled = false
    ctx.drawImage(off, 0, 0, geom.width, geom.height)

    const path = navigation?.path || []
    if (path.length > 1) {
      ctx.strokeStyle = '#f97316'
      ctx.lineWidth = 2.5
      ctx.beginPath()
      path.forEach(([x, z], i) => {
        const [px, py] = geom.toPx(x, z)
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py)
      })
      ctx.stroke()
    }
    for (const t of navigation?.targets || []) {
      if (!t.world) continue
      const [px, py] = geom.toPx(t.world[0], t.world[2])
      ctx.fillStyle = t.id === navigation.target_id ? '#f97316' : '#facc15'
      ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill()
    }
    if (navigation?.goal) {
      const [gx, gy] = geom.toPx(navigation.goal[0], navigation.goal[1])
      ctx.strokeStyle = '#f97316'
      ctx.lineWidth = 2
      ctx.beginPath(); ctx.arc(gx, gy, 7, 0, 2 * Math.PI); ctx.stroke()
    }
    if (position) {
      const [px, py] = geom.toPx(position[0], position[2])
      ctx.fillStyle = '#34d399'
      ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill()
      ctx.strokeStyle = '#ffffff'
      ctx.lineWidth = 1.5
      ctx.stroke()
    }
  }, [grid, cells, geom, navigation, position])

  const handleClick = (e) => {
    if (!geom) return
    const rect = e.currentTarget.getBoundingClientRect()
    const px = ((e.clientX - rect.left) / rect.width) * geom.width
    const py = ((e.clientY - rect.top) / rect.height) * geom.height
    const [x, z] = geom.toWorld(px, py)
    onSetGoal(x, z)
  }

  const manual = navigation?.goal_source === 'manual'
  return (
    <div className="glass-panel h-full flex flex-col overflow-hidden">
      <div className="px-4 py-3 flex items-center justify-between border-b border-white/10">
        <h3 className="text-sm font-semibold tracking-wide flex items-center gap-2 text-gray-200">
          <MapIcon className="w-4 h-4 text-cyan-400" /> OCCUPANCY + A*
        </h3>
        {manual && (
          <button onClick={onClearGoal} className="text-xs flex items-center gap-1 px-2 py-1 rounded bg-white/5 hover:bg-white/10 border border-white/10">
            <X className="w-3 h-3" /> clear goal
          </button>
        )}
      </div>
      <div className="flex-grow flex items-center justify-center p-3 bg-black/40 min-h-[280px]">
        {grid ? (
          <canvas ref={canvasRef} onClick={handleClick} title="Click to send the robot to this point"
                  className="max-w-full max-h-full cursor-crosshair rounded" style={{ imageRendering: 'pixelated' }} />
        ) : (
          <span className="text-gray-500 text-sm">The grid appears once the SLAM map exists</span>
        )}
      </div>
      <div className="px-4 py-2 text-[11px] font-mono text-gray-500 flex flex-wrap gap-x-4 gap-y-1 border-t border-white/10">
        <span><span style={{ color: 'rgb(30,64,75)' }}>■</span> free</span>
        <span><span className="text-red-500">■</span> obstacle</span>
        <span><span className="text-emerald-400">●</span> robot</span>
        <span><span className="text-yellow-400">●</span> person</span>
        <span className="ml-auto">click = set goal</span>
      </div>
    </div>
  )
}
