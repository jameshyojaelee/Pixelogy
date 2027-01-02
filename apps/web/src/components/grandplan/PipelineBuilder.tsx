import { useMemo, useState } from 'react'
import {
  AlertTriangle,
  Copy,
  Download,
  FileCode2,
  GitBranch,
  ShieldCheck,
  Sliders,
  SplitSquareHorizontal,
  Workflow,
} from 'lucide-react'
import { FORBIDDEN_RETOUCH_OPS } from '@pixelogy/data'
import { clamp, copy, download } from '../../lib/model'
import { Slider } from '../Range'

export type DagLane = 'quant' | 'display'

export interface DagNodeParamSpec {
  key: string
  label: string
  kind: 'number' | 'boolean' | 'string' | 'select'
  value: number | boolean | string
  min?: number
  max?: number
  step?: number
  options?: readonly string[]
  unit?: string
}

export interface PipelineDagNode {
  id: string
  label: string
  op: string
  lane: DagLane
  params: DagNodeParamSpec[]
  outputDtype: 'f32' | 'u16' | 'label-u32' | 'table' | 'rgba8-display'
  recordedUtc?: string
}

export interface PipelineDagEdge {
  id: string
  from: string
  to: string
  /** Read-only tap crossing from QuantDag -> DisplayDag */
  kind?: 'data' | 'display-tap'
}

export interface DagFirewallViolation {
  code:
    | 'DISPLAY_TO_QUANT_VIOLATION'
    | 'FORBIDDEN_RETOUCH_OP'
    | 'CYCLE_DETECTED'
    | 'UNKNOWN_NODE_REF'
    | 'QUANT_NODE_RGBA8_OUTPUT'
  message: string
  edgeId?: string
  nodeId?: string
}

export interface DagFirewallValidationResult {
  valid: boolean
  violations: DagFirewallViolation[]
}

export interface ParameterSweepConfig {
  enabled: boolean
  nodeId: string
  paramKey: string
  min: number
  max: number
  step: number
}

export type PipelineExportFormat = 'yaml' | 'slurm' | 'nextflow' | 'snakemake'

export interface PipelineBuilderProps {
  pipelineName?: string
  initialNodes?: readonly PipelineDagNode[]
  initialEdges?: readonly PipelineDagEdge[]
  onNodesChange?: (nodes: PipelineDagNode[]) => void
  onSelectPreviewPair?: (leftNodeId: string, rightNodeId: string, curtainPct: number) => void
  onExport?: (format: PipelineExportFormat, filename: string, content: string) => void
  onNotify?: (msg: string) => void
}

export const DEFAULT_PIPELINE_NODES: readonly PipelineDagNode[] = [
  {
    id: 'q_open',
    label: 'Raw Source (OME-TIFF)',
    op: 'io.open',
    lane: 'quant',
    outputDtype: 'u16',
    params: [{ key: 'channel', label: 'Channel', kind: 'select', value: 'DAPI', options: ['DAPI', 'GFP', 'mCherry'] }],
  },
  {
    id: 'q_bg',
    label: 'Rolling Ball BG Sub',
    op: 'preprocess.subtractBackground',
    lane: 'quant',
    outputDtype: 'f32',
    params: [{ key: 'radiusPx', label: 'Ball radius', kind: 'number', value: 50, min: 5, max: 250, step: 5, unit: 'px' }],
  },
  {
    id: 'q_seg',
    label: 'InstanSeg Nuclei',
    op: 'segment.instansegOnnx',
    lane: 'quant',
    outputDtype: 'label-u32',
    params: [
      { key: 'probThreshold', label: 'Prob threshold', kind: 'number', value: 0.5, min: 0.1, max: 0.95, step: 0.05 },
      { key: 'minAreaPx', label: 'Min area', kind: 'number', value: 40, min: 5, max: 500, step: 5, unit: 'px²' },
    ],
  },
  {
    id: 'q_quant',
    label: 'Measure Single Cells',
    op: 'quant.measureCells',
    lane: 'quant',
    outputDtype: 'table',
    params: [{ key: 'ringWidthPx', label: 'Cytoplasm ring', kind: 'number', value: 6, min: 1, max: 30, step: 1, unit: 'px' }],
  },
  {
    id: 'd_window',
    label: 'Window / Level + Gamma',
    op: 'display.windowLevel',
    lane: 'display',
    outputDtype: 'rgba8-display',
    params: [
      { key: 'gamma', label: 'Gamma (display only)', kind: 'number', value: 1.0, min: 0.2, max: 3.0, step: 0.05 },
      { key: 'lut', label: 'LUT', kind: 'select', value: 'Cyan', options: ['Gray', 'Cyan', 'Magenta', 'Viridis'] },
    ],
  },
  {
    id: 'd_overlay',
    label: 'Mask Contour Overlay',
    op: 'display.overlayContours',
    lane: 'display',
    outputDtype: 'rgba8-display',
    params: [{ key: 'showIds', label: 'Show cell IDs', kind: 'boolean', value: true }],
  },
] as const

export const DEFAULT_PIPELINE_EDGES: readonly PipelineDagEdge[] = [
  { id: 'e1', from: 'q_open', to: 'q_bg', kind: 'data' },
  { id: 'e2', from: 'q_bg', to: 'q_seg', kind: 'data' },
  { id: 'e3', from: 'q_seg', to: 'q_quant', kind: 'data' },
  { id: 'e4', from: 'q_bg', to: 'd_window', kind: 'display-tap' },
  { id: 'e5', from: 'q_seg', to: 'd_overlay', kind: 'display-tap' },
  { id: 'e6', from: 'd_window', to: 'd_overlay', kind: 'data' },
] as const

const FORBIDDEN_RETOUCH_SET = new Set<string>(FORBIDDEN_RETOUCH_OPS)

export function validateDagFirewall(
  nodes: readonly PipelineDagNode[],
  edges: readonly PipelineDagEdge[],
): DagFirewallValidationResult {
  const violations: DagFirewallViolation[] = []
  const byId = new Map<string, PipelineDagNode>()
  for (const node of nodes) {
    byId.set(node.id, node)
    if (FORBIDDEN_RETOUCH_SET.has(node.op) || node.op.startsWith('retouch.')) {
      violations.push({
        code: 'FORBIDDEN_RETOUCH_OP',
        nodeId: node.id,
        message: `Node '${node.id}' uses forbidden destructive retouch op '${node.op}'.`,
      })
    }
    if (node.lane === 'quant' && node.outputDtype === 'rgba8-display') {
      violations.push({
        code: 'QUANT_NODE_RGBA8_OUTPUT',
        nodeId: node.id,
        message: `QuantDag node '${node.id}' cannot emit 8-bit display-rendered RGBA buffers.`,
      })
    }
  }

  const adj = new Map<string, string[]>()
  for (const node of nodes) adj.set(node.id, [])

  for (const edge of edges) {
    const src = byId.get(edge.from)
    const dst = byId.get(edge.to)
    if (!src || !dst) {
      violations.push({
        code: 'UNKNOWN_NODE_REF',
        edgeId: edge.id,
        message: `Edge '${edge.id}' references unknown node (${edge.from} -> ${edge.to}).`,
      })
      continue
    }
    if (src.lane === 'display' && dst.lane === 'quant') {
      violations.push({
        code: 'DISPLAY_TO_QUANT_VIOLATION',
        edgeId: edge.id,
        message: `Firewall breach: DisplayDag node '${src.id}' cannot feed QuantDag node '${dst.id}'.`,
      })
    }
    adj.get(src.id)!.push(dst.id)
  }

  // Kahn's topological sort for cycle detection
  const inDegree = new Map<string, number>()
  for (const node of nodes) inDegree.set(node.id, 0)
  for (const edge of edges) {
    if (byId.has(edge.from) && byId.has(edge.to)) {
      inDegree.set(edge.to, (inDegree.get(edge.to) ?? 0) + 1)
    }
  }
  const queue: string[] = []
  for (const [id, deg] of inDegree) {
    if (deg === 0) queue.push(id)
  }
  let visited = 0
  while (queue.length > 0) {
    const cur = queue.shift()!
    visited++
    for (const next of adj.get(cur) ?? []) {
      const nextDeg = (inDegree.get(next) ?? 1) - 1
      inDegree.set(next, nextDeg)
      if (nextDeg === 0) queue.push(next)
    }
  }
  if (visited < nodes.length) {
    violations.push({
      code: 'CYCLE_DETECTED',
      message: 'Pipeline graph contains a directed cycle; QuantDag must be strictly acyclic.',
    })
  }

  return { valid: violations.length === 0, violations }
}

export function expandParameterSweep(config: ParameterSweepConfig): number[] {
  if (!config.enabled || !Number.isFinite(config.step) || config.step <= 0) return []
  const lo = Math.min(config.min, config.max)
  const hi = Math.max(config.min, config.max)
  const values: number[] = []
  const maxPoints = 64
  for (let v = lo; v <= hi + config.step * 1e-6 && values.length < maxPoints; v += config.step) {
    values.push(Number(v.toFixed(6)))
  }
  return values
}

export function serializePipelineExport(
  format: PipelineExportFormat,
  pipelineName: string,
  nodes: readonly PipelineDagNode[],
  edges: readonly PipelineDagEdge[],
  sweep?: ParameterSweepConfig,
): { filename: string; content: string } {
  const safeName =
    pipelineName
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, '_')
      .replace(/^_+|_+$/g, '') || 'pixelogy_pipeline'
  const quantNodes = nodes.filter((n) => n.lane === 'quant')
  const displayNodes = nodes.filter((n) => n.lane === 'display')
  const sweepVals = sweep ? expandParameterSweep(sweep) : []

  if (format === 'yaml') {
    const lines = [
      'schema_version: pixelogy-pipeline-v1',
      `name: ${safeName}`,
      'firewall:',
      '  enforce_display_quant_isolation: true',
      '  quant_float_policy: exact-u64-i128-and-neumaier-f64',
      'quant_dag:',
      ...quantNodes.flatMap((n) => [
        `  - id: ${n.id}`,
        `    op: ${n.op}`,
        `    dtype: ${n.outputDtype}`,
        `    params: ${JSON.stringify(Object.fromEntries(n.params.map((p) => [p.key, p.value])))}`,
      ]),
      'display_dag:',
      ...displayNodes.flatMap((n) => [
        `  - id: ${n.id}`,
        `    op: ${n.op}`,
        `    params: ${JSON.stringify(Object.fromEntries(n.params.map((p) => [p.key, p.value])))}`,
      ]),
      'edges:',
      ...edges.map((e) => `  - { from: ${e.from}, to: ${e.to}, kind: ${e.kind ?? 'data'} }`),
    ]
    if (sweep?.enabled && sweepVals.length > 0) {
      lines.push(
        'parameter_sweep:',
        `  node_id: ${sweep.nodeId}`,
        `  param: ${sweep.paramKey}`,
        `  values: [${sweepVals.join(', ')}]`,
      )
    }
    return { filename: `${safeName}.pixelogy-pipeline.yaml`, content: lines.join('\n') + '\n' }
  }

  if (format === 'slurm') {
    const arrayLine =
      sweep?.enabled && sweepVals.length > 1
        ? `#SBATCH --array=0-${sweepVals.length - 1}`
        : '# Single-run QuantDag batch job'
    const content = [
      '#!/usr/bin/env bash',
      `#SBATCH --job-name=${safeName}`,
      '#SBATCH --partition=cpu',
      '#SBATCH --prefer=v6',
      '#SBATCH --cpus-per-task=16',
      '#SBATCH --mem=64G',
      '#SBATCH --time=04:00:00',
      arrayLine,
      '',
      'set -euo pipefail',
      `PIPELINE="${safeName}.pixelogy-pipeline.yaml"`,
      sweep?.enabled && sweepVals.length > 0
        ? `SWEEP_VALS=(${sweepVals.join(' ')})\nVAL="\${SWEEP_VALS[\${SLURM_ARRAY_TASK_ID:-0}]}"\npixelogy run "$PIPELINE" --quant-only --override "${sweep.nodeId}.${sweep.paramKey}=\${VAL}" --out "results/run_\${SLURM_ARRAY_TASK_ID:-0}"`
        : 'pixelogy run "$PIPELINE" --quant-only --out results/',
      '',
    ].join('\n')
    return { filename: `${safeName}.sbatch`, content }
  }

  if (format === 'nextflow') {
    const content = [
      'nextflow.enable.dsl = 2',
      '',
      `params.input    = 'data/*.ome.tif'`,
      `params.pipeline = '${safeName}.pixelogy-pipeline.yaml'`,
      `params.outdir   = 'results/${safeName}'`,
      '',
      'process PIXELOGY_QUANT_DAG {',
      '    tag "$meta.id"',
      '    publishDir "${params.outdir}", mode: "copy"',
      '    cpus 8',
      '    memory "32 GB"',
      '',
      '    input:',
      '    tuple val(meta), path(image)',
      '    path pipeline_yaml',
      '',
      '    output:',
      '    tuple val(meta), path("*.parquet"), emit: measurements',
      '    path "versions.yml",                emit: versions',
      '',
      '    script:',
      '    """',
      '    pixelogy run ${pipeline_yaml} --input ${image} --quant-only --out .',
      '    """',
      '}',
      '',
      'workflow {',
      '    ch_images = Channel.fromPath(params.input).map { f -> [[id: f.baseName], f] }',
      '    PIXELOGY_QUANT_DAG(ch_images, file(params.pipeline))',
      '}',
      '',
    ].join('\n')
    return { filename: `${safeName}.nf`, content }
  }

  // snakemake
  const content = [
    `# Snakemake workflow generated from Pixelogy QuantDag (${safeName})`,
    'SAMPLES = glob_wildcards("data/{sample}.ome.tif").sample',
    '',
    'rule all:',
    '    input:',
    '        expand("results/{sample}/measurements.parquet", sample=SAMPLES)',
    '',
    'rule pixelogy_quant_dag:',
    '    input:',
    '        image="data/{sample}.ome.tif",',
    `        pipeline="${safeName}.pixelogy-pipeline.yaml"`,
    '    output:',
    '        "results/{sample}/measurements.parquet"',
    '    threads: 8',
    '    shell:',
    '        "pixelogy run {input.pipeline} --input {input.image} --quant-only --out results/{wildcards.sample}"',
    '',
  ].join('\n')
  return { filename: `${safeName}.Snakefile`, content }
}

export function PipelineBuilder({
  pipelineName = 'Nuclei_Quant_Pipeline',
  initialNodes = DEFAULT_PIPELINE_NODES,
  initialEdges = DEFAULT_PIPELINE_EDGES,
  onNodesChange,
  onSelectPreviewPair,
  onExport,
  onNotify,
}: PipelineBuilderProps) {
  const [nodes, setNodes] = useState<PipelineDagNode[]>(() =>
    initialNodes.map((n) => ({ ...n, params: n.params.map((p) => ({ ...p })) })),
  )
  const [edges] = useState<PipelineDagEdge[]>(() => [...initialEdges])
  const [selectedNodeId, setSelectedNodeId] = useState<string>(initialNodes[1]?.id ?? initialNodes[0]?.id ?? '')
  const [previewLeftId, setPreviewLeftId] = useState<string>(initialNodes[0]?.id ?? '')
  const [previewRightId, setPreviewRightId] = useState<string>(initialNodes[2]?.id ?? initialNodes[1]?.id ?? '')
  const [curtainPct, setCurtainPct] = useState<number>(50)
  const [sweep, setSweep] = useState<ParameterSweepConfig>({
    enabled: false,
    nodeId: 'q_seg',
    paramKey: 'probThreshold',
    min: 0.35,
    max: 0.75,
    step: 0.1,
  })
  const [activeExport, setActiveExport] = useState<{ format: PipelineExportFormat; filename: string; content: string } | null>(
    null,
  )

  const validation = useMemo(() => validateDagFirewall(nodes, edges), [nodes, edges])
  const quantNodes = useMemo(() => nodes.filter((n) => n.lane === 'quant'), [nodes])
  const displayNodes = useMemo(() => nodes.filter((n) => n.lane === 'display'), [nodes])
  const selectedNode = useMemo(() => nodes.find((n) => n.id === selectedNodeId) ?? null, [nodes, selectedNodeId])
  const sweepValues = useMemo(() => expandParameterSweep(sweep), [sweep])

  const numericQuantParams = useMemo(() => {
    const out: Array<{ nodeId: string; nodeLabel: string; paramKey: string; paramLabel: string }> = []
    for (const n of quantNodes) {
      for (const p of n.params) {
        if (p.kind === 'number') {
          out.push({ nodeId: n.id, nodeLabel: n.label, paramKey: p.key, paramLabel: p.label })
        }
      }
    }
    return out
  }, [quantNodes])

  function updateNodeParam(nodeId: string, paramKey: string, nextVal: number | boolean | string) {
    setNodes((prev) => {
      const updated = prev.map((n) =>
        n.id !== nodeId
          ? n
          : {
              ...n,
              params: n.params.map((p) => (p.key === paramKey ? { ...p, value: nextVal } : p)),
            },
      )
      onNodesChange?.(updated)
      return updated
    })
  }

  function handleExportClick(format: PipelineExportFormat) {
    const exported = serializePipelineExport(format, pipelineName, nodes, edges, sweep)
    setActiveExport({ format, ...exported })
    onExport?.(format, exported.filename, exported.content)
  }

  function updatePreview(left: string, right: string, pct: number) {
    setPreviewLeftId(left)
    setPreviewRightId(right)
    setCurtainPct(pct)
    onSelectPreviewPair?.(left, right, pct)
  }

  return (
    <section
      className="card stack"
      data-testid="grandplan-pipeline-builder"
      aria-label="Live-Recorded QuantDag Pipeline Builder"
      style={{ gap: 11 }}
    >
      {/* Header & Firewall Verdict */}
      <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
        <div className="row" style={{ gap: 6 }}>
          <Workflow size={14} />
          <strong style={{ fontSize: 13 }}>QuantDag Pipeline Builder</strong>
          <span className="mono" style={{ fontSize: 11, color: 'var(--muted)' }}>
            {pipelineName}
          </span>
        </div>
        <span
          className={'tag ' + (validation.valid ? 'green' : 'danger')}
          data-testid="dag-firewall-badge"
        >
          {validation.valid ? (
            <>
              <ShieldCheck size={11} style={{ display: 'inline', marginRight: 3 }} />
              Firewall Verified
            </>
          ) : (
            <>
              <AlertTriangle size={11} style={{ display: 'inline', marginRight: 3 }} />
              {validation.violations.length} Breach{validation.violations.length === 1 ? '' : 'es'}
            </>
          )}
        </span>
      </div>

      {/* Firewall Violations Alert */}
      {!validation.valid && (
        <div className="ruo-banner" role="alert" data-testid="dag-firewall-violations">
          <AlertTriangle size={14} />
          <div className="stack" style={{ gap: 2 }}>
            {validation.violations.map((v, i) => (
              <span key={i}>{v.message}</span>
            ))}
          </div>
        </div>
      )}

      {/* Dual-Lane Graph: QuantDag vs DisplayDag */}
      <div className="stack" style={{ gap: 8 }}>
        {/* QuantDag Lane */}
        <div
          data-testid="quant-dag-lane"
          style={{
            padding: 10,
            borderRadius: 6,
            background: 'var(--panel)',
            border: '1px solid color-mix(in srgb, var(--green) 42%, var(--rim))',
          }}
        >
          <div className="row" style={{ marginBottom: 7 }}>
            <strong style={{ fontSize: 11.5, color: 'var(--green)' }}>
              QuantDag · Raw Float32 / 16-bit Measurement Lane (Deterministic)
            </strong>
            <span className="mono" style={{ fontSize: 10, color: 'var(--muted)' }}>
              {quantNodes.length} nodes
            </span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6 }}>
            {quantNodes.map((node, idx) => {
              const active = node.id === selectedNodeId
              return (
                <div key={node.id} className="row" style={{ gap: 6 }}>
                  <button
                    type="button"
                    data-testid={`dag-node-${node.id}`}
                    aria-pressed={active}
                    className={active ? 'active' : 'secondary'}
                    onClick={() => setSelectedNodeId(node.id)}
                    style={{
                      flexDirection: 'column',
                      alignItems: 'flex-start',
                      gap: 2,
                      padding: '6px 9px',
                      borderColor: active ? 'var(--focus)' : 'var(--rim)',
                    }}
                  >
                    <strong style={{ fontSize: 11.5 }}>{node.label}</strong>
                    <small className="mono" style={{ fontSize: 10, color: 'var(--muted)' }}>
                      {node.op} · {node.outputDtype}
                    </small>
                  </button>
                  {idx < quantNodes.length - 1 && (
                    <span className="mono" aria-hidden="true" style={{ color: 'var(--muted)' }}>
                      →
                    </span>
                  )}
                </div>
              )
            })}
          </div>
        </div>

        {/* Visual Firewall Divider */}
        <div
          role="separator"
          aria-label="QuantDag to DisplayDag one-way firewall"
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            padding: '4px 8px',
            borderRadius: 4,
            border: '1px dashed var(--amber)',
            background: 'color-mix(in srgb, var(--amber) 8%, var(--well))',
            fontSize: 10.5,
            fontFamily: 'var(--mono)',
            color: 'var(--amber)',
          }}
        >
          <ShieldCheck size={12} />
          <span>DISPLAY ≠ QUANTIFICATION FIREWALL · Read-only down-taps only (Display → Quant blocked)</span>
        </div>

        {/* DisplayDag Lane */}
        <div
          data-testid="display-dag-lane"
          style={{
            padding: 10,
            borderRadius: 6,
            background: 'var(--well)',
            border: '1px solid var(--rim)',
          }}
        >
          <div className="row" style={{ marginBottom: 7 }}>
            <strong style={{ fontSize: 11.5, color: 'var(--focus)' }}>
              DisplayDag · LUT / Gamma / Viewport Overlay Lane (Non-Analytical)
            </strong>
            <span className="mono" style={{ fontSize: 10, color: 'var(--muted)' }}>
              {displayNodes.length} nodes
            </span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 6 }}>
            {displayNodes.map((node, idx) => {
              const active = node.id === selectedNodeId
              return (
                <div key={node.id} className="row" style={{ gap: 6 }}>
                  <button
                    type="button"
                    data-testid={`dag-node-${node.id}`}
                    aria-pressed={active}
                    className={active ? 'active' : 'secondary'}
                    onClick={() => setSelectedNodeId(node.id)}
                    style={{
                      flexDirection: 'column',
                      alignItems: 'flex-start',
                      gap: 2,
                      padding: '6px 9px',
                      borderColor: active ? 'var(--focus)' : 'var(--line)',
                    }}
                  >
                    <strong style={{ fontSize: 11.5 }}>{node.label}</strong>
                    <small className="mono" style={{ fontSize: 10, color: 'var(--muted)' }}>
                      {node.op} · display-only
                    </small>
                  </button>
                  {idx < displayNodes.length - 1 && (
                    <span className="mono" aria-hidden="true" style={{ color: 'var(--muted)' }}>
                      →
                    </span>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      </div>

      {/* Node Parameter Inspector */}
      {selectedNode && (
        <div
          className="card stack"
          data-testid="dag-node-inspector"
          style={{ gap: 7, padding: 10, background: 'var(--panel)' }}
        >
          <div className="row">
            <strong>
              <Sliders size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
              Inspector: {selectedNode.label}
            </strong>
            <span className={'tag ' + (selectedNode.lane === 'quant' ? 'green' : '')}>
              {selectedNode.lane === 'quant' ? 'QuantDag' : 'DisplayDag'} · {selectedNode.op}
            </span>
          </div>

          {selectedNode.params.map((param) => (
            <div key={param.key} className="row" style={{ gap: 8 }}>
              <label
                htmlFor={`param-${selectedNode.id}-${param.key}`}
                style={{ flex: '1 1 130px', fontSize: 11.5, color: 'var(--sub)' }}
              >
                {param.label}
                {param.unit ? ` (${param.unit})` : ''}
              </label>

              {param.kind === 'number' && typeof param.value === 'number' && (
                <input
                  id={`param-${selectedNode.id}-${param.key}`}
                  type="number"
                  min={param.min}
                  max={param.max}
                  step={param.step ?? 1}
                  value={param.value}
                  onChange={(e) => {
                    const num = Number(e.target.value)
                    if (Number.isFinite(num)) updateNodeParam(selectedNode.id, param.key, num)
                  }}
                  style={{ width: 92, fontFamily: 'var(--mono)', fontSize: 11.5 }}
                />
              )}

              {param.kind === 'select' && typeof param.value === 'string' && (
                <select
                  id={`param-${selectedNode.id}-${param.key}`}
                  value={param.value}
                  onChange={(e) => updateNodeParam(selectedNode.id, param.key, e.target.value)}
                >
                  {(param.options ?? []).map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              )}

              {param.kind === 'boolean' && typeof param.value === 'boolean' && (
                <input
                  id={`param-${selectedNode.id}-${param.key}`}
                  type="checkbox"
                  checked={param.value}
                  onChange={(e) => updateNodeParam(selectedNode.id, param.key, e.target.checked)}
                />
              )}

              {param.kind === 'string' && typeof param.value === 'string' && (
                <input
                  id={`param-${selectedNode.id}-${param.key}`}
                  type="text"
                  value={param.value}
                  onChange={(e) => updateNodeParam(selectedNode.id, param.key, e.target.value)}
                  style={{ width: 140, fontSize: 11.5 }}
                />
              )}
            </div>
          ))}
        </div>
      )}

      {/* Split-Curtain Intermediate Preview Selector */}
      <div
        className="card stack"
        data-testid="split-curtain-selector"
        style={{ gap: 7, padding: 10, background: 'var(--well)' }}
      >
        <div className="row">
          <strong style={{ fontSize: 12 }}>
            <SplitSquareHorizontal size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
            Split-Curtain Intermediate Preview
          </strong>
          <span className="mono" style={{ fontSize: 11, color: 'var(--sub)' }}>
            Curtain {curtainPct}%
          </span>
        </div>
        <div className="row" style={{ gap: 6, flexWrap: 'wrap' }}>
          <label className="row" style={{ gap: 5, flex: '1 1 130px', fontSize: 11 }}>
            Left
            <select
              aria-label="Split curtain left stage"
              value={previewLeftId}
              onChange={(e) => updatePreview(e.target.value, previewRightId, curtainPct)}
              style={{ flex: 1 }}
            >
              {nodes.map((n) => (
                <option key={n.id} value={n.id}>
                  {n.label}
                </option>
              ))}
            </select>
          </label>
          <label className="row" style={{ gap: 5, flex: '1 1 130px', fontSize: 11 }}>
            Right
            <select
              aria-label="Split curtain right stage"
              value={previewRightId}
              onChange={(e) => updatePreview(previewLeftId, e.target.value, curtainPct)}
              style={{ flex: 1 }}
            >
              {nodes.map((n) => (
                <option key={n.id} value={n.id}>
                  {n.label}
                </option>
              ))}
            </select>
          </label>
        </div>
        <Slider
          name="Split curtain position (%)"
          min={0}
          max={100}
          step={1}
          value={curtainPct}
          set={(v) => updatePreview(previewLeftId, previewRightId, clamp(Math.round(v), 0, 100))}
        />
      </div>

      {/* Parameter Sweep Config */}
      <div
        className="card stack"
        data-testid="parameter-sweep-config"
        style={{ gap: 7, padding: 10, background: 'var(--panel)' }}
      >
        <div className="row">
          <strong style={{ fontSize: 12 }}>
            <GitBranch size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
            Parameter Sweep Config
          </strong>
          <label className="row" style={{ gap: 5, fontSize: 11, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={sweep.enabled}
              onChange={(e) => setSweep((prev) => ({ ...prev, enabled: e.target.checked }))}
            />
            Enable Sweep
          </label>
        </div>

        {sweep.enabled && (
          <div className="stack" style={{ gap: 6 }}>
            <select
              aria-label="Sweep target parameter"
              value={`${sweep.nodeId}.${sweep.paramKey}`}
              onChange={(e) => {
                const [nodeId = '', paramKey = ''] = e.target.value.split('.')
                setSweep((prev) => ({ ...prev, nodeId, paramKey }))
              }}
            >
              {numericQuantParams.map((item) => (
                <option key={`${item.nodeId}.${item.paramKey}`} value={`${item.nodeId}.${item.paramKey}`}>
                  {item.nodeLabel} · {item.paramLabel}
                </option>
              ))}
            </select>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 6 }}>
              <label className="stack" style={{ gap: 2, fontSize: 10.5 }}>
                Min
                <input
                  type="number"
                  step={0.05}
                  value={sweep.min}
                  onChange={(e) => setSweep((prev) => ({ ...prev, min: Number(e.target.value) || 0 }))}
                />
              </label>
              <label className="stack" style={{ gap: 2, fontSize: 10.5 }}>
                Max
                <input
                  type="number"
                  step={0.05}
                  value={sweep.max}
                  onChange={(e) => setSweep((prev) => ({ ...prev, max: Number(e.target.value) || 0 }))}
                />
              </label>
              <label className="stack" style={{ gap: 2, fontSize: 10.5 }}>
                Step
                <input
                  type="number"
                  step={0.05}
                  min={0.001}
                  value={sweep.step}
                  onChange={(e) => setSweep((prev) => ({ ...prev, step: Math.max(0.001, Number(e.target.value) || 0.1) }))}
                />
              </label>
            </div>
            <small className="mono" style={{ color: 'var(--sub)' }}>
              {sweepValues.length} grid point{sweepValues.length === 1 ? '' : 's'}: [{sweepValues.slice(0, 6).join(', ')}
              {sweepValues.length > 6 ? ', …' : ''}]
            </small>
          </div>
        )}
      </div>

      {/* 1-Click Export Buttons */}
      <div className="stack" style={{ gap: 6 }}>
        <strong style={{ fontSize: 11.5 }}>
          <FileCode2 size={12} style={{ display: 'inline', verticalAlign: '-2px', marginRight: 5 }} />
          1-Click Zero-Lock-In Pipeline Export
        </strong>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 6 }}>
          {(
            [
              ['yaml', '.pixelogy-pipeline.yaml'],
              ['slurm', 'Slurm (.sbatch)'],
              ['nextflow', 'Nextflow nf-core (.nf)'],
              ['snakemake', 'Snakemake (Snakefile)'],
            ] as const
          ).map(([fmt, label]) => (
            <button
              key={fmt}
              type="button"
              className={activeExport?.format === fmt ? 'primary' : 'secondary'}
              data-testid={`export-pipeline-${fmt}`}
              disabled={!validation.valid}
              onClick={() => handleExportClick(fmt)}
              style={{ fontSize: 11 }}
            >
              <Download size={12} /> {label}
            </button>
          ))}
        </div>

        {activeExport && (
          <div className="stack" style={{ gap: 5 }} data-testid="pipeline-export-preview">
            <div className="row">
              <small className="mono">{activeExport.filename}</small>
              <div className="row" style={{ gap: 4 }}>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => copy(activeExport.content, (m) => onNotify?.(m))}
                >
                  <Copy size={11} /> Copy
                </button>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => download(activeExport.filename, activeExport.content)}
                >
                  <Download size={11} /> Save
                </button>
              </div>
            </div>
            <pre style={{ maxHeight: 160, fontSize: 10.5, margin: 0 }}>{activeExport.content}</pre>
          </div>
        )}
      </div>
    </section>
  )
}
