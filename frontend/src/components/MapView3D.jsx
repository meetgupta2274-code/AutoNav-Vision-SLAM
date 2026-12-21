import { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Line, Grid } from '@react-three/drei'
import * as THREE from 'three'
import { Box } from 'lucide-react'

// SLAM world frame: x right, y down, z forward (OpenCV camera convention).
// Rotating 180 degrees about x shows it y-up without mirroring the scene.
const WORLD_TO_VIEW = [Math.PI, 0, 0]

function PointCloud({ points, colors }) {
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.Float32BufferAttribute(points, 3))
    const c = new Float32Array(colors.length)
    for (let i = 0; i < colors.length; i++) c[i] = colors[i] / 255
    g.setAttribute('color', new THREE.BufferAttribute(c, 3))
    return g
  }, [points, colors])
  return (
    <points geometry={geometry}>
      <pointsMaterial size={0.03} vertexColors sizeAttenuation />
    </points>
  )
}

function CameraMarker({ position, forward, color, size = 0.08 }) {
  const tip = [position[0] + forward[0] * size * 2.5, position[1] + forward[1] * size * 2.5, position[2] + forward[2] * size * 2.5]
  return (
    <group>
      <mesh position={position}>
        <sphereGeometry args={[size * 0.6, 12, 12]} />
        <meshBasicMaterial color={color} />
      </mesh>
      <Line points={[position, tip]} color={color} lineWidth={2} />
    </group>
  )
}

function triples(flat) {
  const out = []
  for (let i = 0; i + 2 < flat.length; i += 3) out.push([flat[i], flat[i + 1], flat[i + 2]])
  return out
}

export default function MapView3D({ map, path }) {
  const traj = useMemo(() => (map ? triples(map.trajectory) : []), [map])
  const loops = useMemo(() => {
    const out = []
    const flat = map?.loops || []
    for (let i = 0; i + 5 < flat.length; i += 6) out.push([flat.slice(i, i + 3), flat.slice(i + 3, i + 6)])
    return out
  }, [map])
  const floorY = map?.grid?.floor_y ?? null
  const pathPts = useMemo(
    () => (path && path.length > 1 && floorY !== null ? path.map(([x, z]) => [x, floorY, z]) : null),
    [path, floorY],
  )

  return (
    <div className="glass-panel h-full flex flex-col overflow-hidden">
      <div className="px-4 py-3 flex items-center justify-between border-b border-white/10">
        <h3 className="text-sm font-semibold tracking-wide flex items-center gap-2 text-gray-200">
          <Box className="w-4 h-4 text-indigo-400" /> 3D MAP
        </h3>
        <span className="text-xs font-mono text-gray-400">
          {map ? `${map.points.length / 3} pts · ${map.keyframes.length} KFs` : 'waiting for map...'}
        </span>
      </div>
      <div className="flex-grow min-h-[280px] bg-black/40">
        {/* Start behind and above the first camera, looking along its view direction (-z in view space). */}
        <Canvas camera={{ position: [0, 1.4, 1.6], fov: 55, near: 0.01, far: 200 }}>
          <color attach="background" args={['#070a12']} />
          <OrbitControls makeDefault enableDamping target={[0, 0, -1]} />
          <group rotation={WORLD_TO_VIEW}>
            {floorY !== null && (
              <Grid position={[0, floorY, 0]} args={[20, 20]} cellSize={0.25} sectionSize={1}
                    cellColor="#1f2937" sectionColor="#334155" fadeDistance={15} infiniteGrid />
            )}
            {map && map.points.length > 0 && <PointCloud points={map.points} colors={map.colors} />}
            {traj.length > 1 && <Line points={traj} color="#34d399" lineWidth={2} />}
            {loops.map((pair, i) => (
              <Line key={`loop-${i}`} points={pair} color="#facc15" lineWidth={3} />
            ))}
            {map?.keyframes.map((k, i) => (
              <CameraMarker key={i} position={k.slice(0, 3)} forward={k.slice(3, 6)} color="#6366f1" size={0.03} />
            ))}
            {map?.current && (
              <CameraMarker position={map.current.position} forward={map.current.forward} color="#f97316" size={0.06} />
            )}
            {pathPts && <Line points={pathPts} color="#f97316" lineWidth={3} dashed dashSize={0.05} gapSize={0.03} />}
          </group>
        </Canvas>
      </div>
      <div className="px-4 py-2 text-[11px] font-mono text-gray-500 flex gap-4 border-t border-white/10">
        <span><span className="text-emerald-400">━</span> trajectory</span>
        <span><span className="text-indigo-400">●</span> keyframes</span>
        <span><span className="text-yellow-400">━</span> loop</span>
        <span><span className="text-orange-400">●</span> camera / path</span>
        <span className="ml-auto">drag to orbit · scroll to zoom</span>
      </div>
    </div>
  )
}
