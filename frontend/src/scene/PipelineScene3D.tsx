import { Component, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { Grid, Html, OrbitControls, Sparkles } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import * as THREE from 'three';

import { PIPELINE_EDGES, STAGES } from '@/lib/constants';
import type { PipelineMode, StageId, StageMeta, StageState } from '@/types';

interface PipelineSceneProps {
  mode: PipelineMode;
  stageStates: Record<StageId, StageState>;
  selectedStage: StageId;
  currentStep: number;
  hudHidden: boolean;
  cameraResetKey: number;
  onSelectStage: (id: StageId) => void;
}

const MODE_THEME = {
  mlops: {
    primary: '#22d3ee',
    secondary: '#10b981',
    accent: '#3b82f6',
    nodeIdle: '#1e3a5f',
    nodeIdleEmissive: '#0c4a6e',
    bg: '#050c1a',
    fog: '#050c1a',
    gridCell: '#153454',
    gridSection: '#1f5a87',
  },
  llmops: {
    primary: '#a78bfa',
    secondary: '#22d3ee',
    accent: '#6366f1',
    nodeIdle: '#2e2161',
    nodeIdleEmissive: '#4c1d95',
    bg: '#08061a',
    fog: '#08061a',
    gridCell: '#251e54',
    gridSection: '#4e3da3',
  },
} as const;

function colorForState(state: StageState, mode: PipelineMode): string {
  if (state === 'done') return '#10b981';
  if (state === 'failed') return '#ef4444';
  if (state === 'active') return MODE_THEME[mode].primary;
  return MODE_THEME[mode].primary;
}

function emissiveForState(state: StageState, mode: PipelineMode, isLoop: boolean): string {
  if (state === 'done') return '#10b981';
  if (state === 'failed') return '#ef4444';
  if (state === 'active') return MODE_THEME[mode].primary;
  return isLoop ? '#92400e' : MODE_THEME[mode].nodeIdleEmissive;
}

function detectWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    return Boolean(gl);
  } catch {
    return false;
  }
}

class SceneErrorBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

function StageNodeMesh({
  meta,
  state,
  mode,
  selected,
  showLabel,
  onSelect,
}: {
  meta: StageMeta;
  state: StageState;
  mode: PipelineMode;
  selected: boolean;
  showLabel: boolean;
  onSelect: () => void;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const coreRef = useRef<THREE.Mesh>(null);
  const haloRef = useRef<THREE.Mesh>(null);
  const [hovered, setHovered] = useState(false);

  const isLoop = meta.id === 'repair' || meta.id === 'debug';
  const mainColor = useMemo(() => colorForState(state, mode), [state, mode]);
  const emissive = useMemo(() => emissiveForState(state, mode, isLoop), [state, mode, isLoop]);
  const emissiveIntensity = state === 'active' ? 1.9 : state === 'failed' ? 1.8 : state === 'done' ? 1.1 : hovered ? 0.95 : 0.62;

  useEffect(() => {
    if (hovered) {
      document.body.style.cursor = 'pointer';
      return () => {
        document.body.style.cursor = 'auto';
      };
    }
  }, [hovered]);

  useFrame((clockState, delta) => {
    const t = clockState.clock.elapsedTime;
    const grp = groupRef.current;
    const core = coreRef.current;
    const halo = haloRef.current;
    if (!grp || !core) return;

    const bobAmp = state === 'active' ? 0.14 : 0.06;
    const phase = meta.position[0] * 0.45;
    grp.position.y = meta.position[1] + Math.sin(t * (state === 'active' ? 2.4 : 1.0) + phase) * bobAmp;

    const targetScale = hovered || selected ? 1.2 : state === 'active' ? 1.12 : 1.0;
    const s = THREE.MathUtils.lerp(grp.scale.x, targetScale, Math.min(1, delta * 8));
    grp.scale.setScalar(s);

    core.rotation.y += delta * (state === 'active' ? 1.3 : isLoop ? 0.6 : 0.25);
    if (meta.geometry === 'octa' || meta.geometry === 'ico' || meta.geometry === 'diamond') {
      core.rotation.x += delta * (state === 'active' ? 0.5 : 0.12);
    }

    if (halo) {
      halo.rotation.z += delta * (state === 'active' ? 1.8 : 0.45);
      const pulse = state === 'active' ? 1.0 + Math.sin(t * 5) * 0.08 : 1.0;
      halo.scale.setScalar(pulse);
    }
  });

  const renderGeometry = () => {
    switch (meta.geometry) {
      case 'octa':
        return <octahedronGeometry args={[0.62, 0]} />;
      case 'diamond':
        return <octahedronGeometry args={[0.72, 0]} />;
      case 'ico':
        return <icosahedronGeometry args={[0.6, 0]} />;
      case 'box':
        return <boxGeometry args={[0.92, 0.92, 0.92]} />;
      case 'hex':
        return <cylinderGeometry args={[0.62, 0.62, 0.68, 6]} />;
      case 'torus':
        return <torusGeometry args={[0.48, 0.14, 16, 40]} />;
      case 'sphere':
      default:
        return <sphereGeometry args={[0.64, 32, 32]} />;
    }
  };

  return (
    <group
      ref={groupRef}
      position={[meta.position[0], meta.position[1], meta.position[2]]}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHovered(true);
      }}
      onPointerOut={() => setHovered(false)}
    >
      {/* Core mesh */}
      <mesh ref={coreRef} castShadow>
        {renderGeometry()}
        <meshStandardMaterial
          color={state === 'pending' ? (isLoop ? (meta.id === 'repair' ? '#b45309' : '#be123c') : MODE_THEME[mode].nodeIdle) : mainColor}
          emissive={meta.id === 'debug' && state === 'pending' ? '#9f1239' : emissive}
          emissiveIntensity={emissiveIntensity}
          roughness={0.2}
          metalness={0.62}
        />
      </mesh>

      {/* Outer translucent wireframe shell */}
      <mesh scale={1.2}>
        {renderGeometry()}
        <meshBasicMaterial
          color={hovered || selected ? '#ffffff' : meta.id === 'repair' ? '#fbbf24' : meta.id === 'debug' ? '#fb7185' : mainColor}
          wireframe
          transparent
          opacity={state === 'active' || selected || hovered ? 0.78 : state === 'done' ? 0.55 : 0.44}
        />
      </mesh>

      {/* Rotating orbital ring for key/selected/active nodes */}
      {(selected || state === 'active' || state === 'failed' || meta.id === 'judge' || meta.id === 'ci_cd' || meta.id === 'done') && (
        <mesh ref={haloRef} rotation={[Math.PI / 2.25, 0, 0]}>
          <torusGeometry args={[1.02, 0.025, 12, 64]} />
          <meshBasicMaterial
            color={selected ? '#f8fafc' : state === 'failed' ? '#ef4444' : state === 'done' ? '#10b981' : MODE_THEME[mode].primary}
            transparent
            opacity={selected ? 0.85 : state === 'active' ? 0.9 : 0.4}
          />
        </mesh>
      )}

      {/* Local dynamic light for active/failed/done beacon */}
      {(state === 'active' || state === 'failed') && (
        <pointLight color={mainColor} intensity={3.2} distance={5.5} decay={2} />
      )}

      {/* Always-mounted floating label (avoids React 19 / drei Html portal removeChild race) */}
      <Html
        position={[0, isLoop ? -1.02 : -1.16, 0]}
        center
        zIndexRange={[5, 0]}
        style={{
          pointerEvents: 'none',
          userSelect: 'none',
          opacity: showLabel || hovered || selected ? 1 : 0,
          transition: 'opacity 180ms ease-out',
        }}
      >
        <div className={`scene-label ${state}${selected ? ' selected' : ''}`}>
          <span className="sl-dot" />
          <span className="sl-name">{meta.label}</span>
        </div>
      </Html>
    </group>
  );
}

function EnergyConduit({
  from,
  to,
  kind,
  fromState,
  toState,
  mode,
}: {
  from: StageMeta;
  to: StageMeta;
  kind: 'main' | 'repair' | 'debug';
  fromState: StageState;
  toState: StageState;
  mode: PipelineMode;
}) {
  const packetRef = useRef<THREE.Mesh>(null);
  const packet2Ref = useRef<THREE.Mesh>(null);

  const { curve, tubeGeo } = useMemo(() => {
    const start = new THREE.Vector3(...from.position);
    const end = new THREE.Vector3(...to.position);
    const mid = start.clone().lerp(end, 0.5);
    if (kind === 'repair') {
      const side = from.position[0] < to.position[0] ? -0.7 : 0.7;
      mid.z += 0.9;
      mid.x += side * 0.45;
      mid.y -= 0.15;
    } else if (kind === 'debug') {
      const side = from.position[1] > to.position[1] ? -0.6 : 0.6;
      mid.x += side * 0.5;
      mid.z += 0.85;
    } else {
      mid.y += Math.sin(start.x * 0.3) * 0.35;
      mid.z += (start.z + end.z) * 0.15;
    }
    const c = new THREE.CatmullRomCurve3([start, mid, end]);
    const g = new THREE.TubeGeometry(c, 32, kind === 'main' ? 0.048 : 0.032, 8, false);
    return { curve: c, tubeGeo: g };
  }, [from.position, to.position, kind]);

  useEffect(() => () => tubeGeo.dispose(), [tubeGeo]);

  const isEnergized = fromState === 'done' || fromState === 'active' || toState === 'active';
  const color =
    kind === 'repair'
      ? '#f59e0b'
      : kind === 'debug'
        ? '#fb7185'
        : isEnergized
          ? fromState === 'done' && toState === 'done'
            ? '#10b981'
            : MODE_THEME[mode].primary
          : MODE_THEME[mode].accent;

  const opacity = isEnergized ? (kind === 'main' ? 0.88 : 0.78) : kind === 'main' ? 0.52 : 0.46;
  const speed = fromState === 'active' || toState === 'active' ? 0.58 : kind === 'main' ? 0.24 : 0.18;

  useFrame((clockState) => {
    const t = clockState.clock.elapsedTime;
    const p1 = packetRef.current;
    const p2 = packet2Ref.current;
    if (p1) {
      const u = (t * speed + from.position[0] * 0.11 + 10) % 1;
      curve.getPointAt(u, p1.position);
    }
    if (p2) {
      const u = (t * speed + from.position[0] * 0.11 + 10.5) % 1;
      curve.getPointAt(u, p2.position);
    }
  });

  return (
    <group>
      <mesh geometry={tubeGeo}>
        <meshBasicMaterial color={color} transparent opacity={opacity} />
      </mesh>
      <mesh ref={packetRef}>
        <sphereGeometry args={[kind === 'main' ? 0.12 : 0.09, 12, 12]} />
        <meshBasicMaterial
          color={kind === 'repair' ? '#fde68a' : kind === 'debug' ? '#fecdd3' : '#e0f2fe'}
          transparent
          opacity={0.95}
        />
      </mesh>
      {isEnergized && (
        <mesh ref={packet2Ref}>
          <sphereGeometry args={[0.075, 10, 10]} />
          <meshBasicMaterial color={color} transparent opacity={0.75} />
        </mesh>
      )}
    </group>
  );
}

function HorizonRings({ mode }: { mode: PipelineMode }) {
  const outerRef = useRef<THREE.Mesh>(null);
  const innerRef = useRef<THREE.Mesh>(null);

  useFrame((_, delta) => {
    if (outerRef.current) outerRef.current.rotation.z += delta * 0.035;
    if (innerRef.current) innerRef.current.rotation.z -= delta * 0.055;
  });

  return (
    <group position={[0.5, 0.2, -7.5]} rotation={[0.18, -0.05, 0]}>
      <mesh ref={outerRef}>
        <torusGeometry args={[12.5, 0.03, 12, 128]} />
        <meshBasicMaterial color={MODE_THEME[mode].primary} transparent opacity={0.14} />
      </mesh>
      <mesh ref={innerRef} rotation={[0.22, 0.12, 0]}>
        <torusGeometry args={[9.4, 0.025, 10, 128]} />
        <meshBasicMaterial color={MODE_THEME[mode].accent} transparent opacity={0.12} />
      </mesh>
    </group>
  );
}

function CameraRig({
  currentStep,
  hudHidden,
  cameraResetKey,
  controlsRef,
}: {
  currentStep: number;
  hudHidden: boolean;
  cameraResetKey: number;
  controlsRef: React.RefObject<OrbitControlsImpl | null>;
}) {
  const { camera } = useThree();
  const userInteractingRef = useRef(false);
  const desiredPos = useRef(new THREE.Vector3(0.4, 2.2, 16.5));
  const desiredTarget = useRef(new THREE.Vector3(0.5, -0.1, 0));
  const transitioningRef = useRef(true);

  useEffect(() => {
    if (hudHidden) {
      desiredPos.current.set(0.55, 1.9, 17.6);
      desiredTarget.current.set(0.55, -0.35, 0);
    } else if (currentStep === 1) {
      desiredPos.current.set(0.45, 2.2, 18.8);
      desiredTarget.current.set(0.45, 0.3, 0);
    } else if (currentStep === 2) {
      desiredPos.current.set(0.55, 2.0, 17.2);
      desiredTarget.current.set(0.55, -0.6, 0);
    } else if (currentStep === 3) {
      desiredPos.current.set(-0.15, 2.4, 14.5);
      desiredTarget.current.set(0.5, 0.25, 0);
    } else if (currentStep === 4) {
      desiredPos.current.set(5.4, 2.2, 14.2);
      desiredTarget.current.set(4.8, 0.2, 0);
    } else {
      desiredPos.current.set(6.2, 2.3, 13.0);
      desiredTarget.current.set(6.4, 0.35, 0);
    }
    transitioningRef.current = true;
  }, [currentStep, hudHidden, cameraResetKey]);

  useEffect(() => {
    const controls = controlsRef.current;
    if (!controls) return;
    const onStart = () => {
      userInteractingRef.current = true;
      transitioningRef.current = false;
    };
    const onEnd = () => {
      userInteractingRef.current = false;
    };
    controls.addEventListener('start', onStart);
    controls.addEventListener('end', onEnd);
    return () => {
      controls.removeEventListener('start', onStart);
      controls.removeEventListener('end', onEnd);
    };
  }, [controlsRef]);

  useFrame((_, delta) => {
    if (!transitioningRef.current || userInteractingRef.current) return;
    const alpha = Math.min(1, delta * 2.2);
    camera.position.lerp(desiredPos.current, alpha);
    const controls = controlsRef.current;
    if (controls) {
      controls.target.lerp(desiredTarget.current, alpha);
      controls.update();
    }
    if (camera.position.distanceTo(desiredPos.current) < 0.08) {
      transitioningRef.current = false;
    }
  });

  return null;
}

function PipelineFallback2D({
  mode,
  stageStates,
  selectedStage,
  onSelectStage,
}: {
  mode: PipelineMode;
  stageStates: Record<StageId, StageState>;
  selectedStage: StageId;
  onSelectStage: (id: StageId) => void;
}) {
  return (
    <div className={`scene-fallback ${mode}`} aria-hidden="false">
      <div className="fallback-grid" />
      <div className="fallback-nodes">
        {STAGES.map((stage) => (
          <button
            key={stage.id}
            type="button"
            onClick={() => onSelectStage(stage.id)}
            className={`fb-node ${stageStates[stage.id]}${selectedStage === stage.id ? ' selected' : ''}`}
          >
            <span className="fb-short">{stage.short}</span>
            <span className="fb-name">{stage.label}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

export function PipelineScene3D({
  mode,
  stageStates,
  selectedStage,
  currentStep,
  hudHidden,
  cameraResetKey,
  onSelectStage,
}: PipelineSceneProps) {
  const [webglOk] = useState(() => detectWebGL());
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const theme = MODE_THEME[mode];
  const stageMap = useMemo(() => {
    const m = new Map<StageId, StageMeta>();
    for (const s of STAGES) m.set(s.id, s);
    return m;
  }, []);

  const showLabels = hudHidden || currentStep === 2;

  const fallback = (
    <PipelineFallback2D
      mode={mode}
      stageStates={stageStates}
      selectedStage={selectedStage}
      onSelectStage={onSelectStage}
    />
  );

  if (!webglOk) return fallback;

  return (
    <div className="scene-host">
      <SceneErrorBoundary fallback={fallback}>
        <Canvas
          camera={{ position: [0.45, 2.2, 18.8], fov: 44, near: 0.1, far: 120 }}
          dpr={[1, 2]}
          gl={{
            antialias: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.35,
            powerPreference: 'high-performance',
          }}
        >
          <color attach="background" args={[theme.bg]} />
          <fog attach="fog" args={[theme.fog, 22, 54]} />

          <ambientLight intensity={0.85} />
          <hemisphereLight args={[theme.primary, '#111d36', 1.15]} />
          <directionalLight position={[10, 14, 14]} intensity={2.2} color="#f8fafc" />
          <directionalLight position={[-12, 6, -6]} intensity={1.35} color={theme.primary} />
          <pointLight position={[0, -2.5, 6]} intensity={2.4} distance={30} color={theme.accent} />
          <pointLight position={[0.5, 3.2, 5]} intensity={1.9} distance={26} color={theme.primary} />

          <HorizonRings mode={mode} />

          <Sparkles
            count={130}
            scale={[26, 11, 14]}
            position={[0.5, 0.3, -1]}
            size={3.2}
            speed={0.32}
            opacity={0.78}
            color={theme.primary}
          />

          <group position={[0, 0.1, 0]}>
            {PIPELINE_EDGES.map((edge) => {
              const from = stageMap.get(edge.from);
              const to = stageMap.get(edge.to);
              if (!from || !to) return null;
              return (
                <EnergyConduit
                  key={`${edge.from}-${edge.to}`}
                  from={from}
                  to={to}
                  kind={edge.kind}
                  fromState={stageStates[edge.from]}
                  toState={stageStates[edge.to]}
                  mode={mode}
                />
              );
            })}

            {STAGES.map((stage) => (
              <StageNodeMesh
                key={stage.id}
                meta={stage}
                state={stageStates[stage.id]}
                mode={mode}
                selected={selectedStage === stage.id}
                showLabel={showLabels}
                onSelect={() => onSelectStage(stage.id)}
              />
            ))}
          </group>

          <Grid
            position={[0, -3.45, 0]}
            args={[60, 60]}
            cellSize={1.2}
            cellThickness={0.55}
            cellColor={theme.gridCell}
            sectionSize={6}
            sectionThickness={1.1}
            sectionColor={theme.gridSection}
            fadeDistance={34}
            fadeStrength={1.6}
            infiniteGrid
          />

          <OrbitControls
            ref={controlsRef}
            enableDamping
            dampingFactor={0.055}
            enablePan={false}
            minDistance={6.5}
            maxDistance={27}
            minPolarAngle={Math.PI * 0.22}
            maxPolarAngle={Math.PI * 0.54}
          />

          <CameraRig
            currentStep={currentStep}
            hudHidden={hudHidden}
            cameraResetKey={cameraResetKey}
            controlsRef={controlsRef}
          />
        </Canvas>
      </SceneErrorBoundary>
      <div className={`scene-vignette ${mode}`} aria-hidden="true" />
    </div>
  );
}
