// Data access: live API first (gpulab serve), static demo export as fallback.
// Every payload carries an evidence tier; the UI shows it next to every chart.

export type Tier = "synthetic_fixture" | "cpu_measurement" | "single_gpu" | "multi_gpu" | "multi_node_rdma";

export interface Scenario { name: string; title: string; expected_findings: string[]; evidence_tier: Tier }
export interface Finding {
  incident_id: string; severity: string; confidence: string; symptom: string; candidate_root_cause: string;
  evidence: string[]; recommended_validation: string[]; remediation: string[]; alternative_explanations: string[];
  explained_by?: string[]; component: string; evidence_type: Tier;
}
export interface Diagnosis { primary: string | null; findings: Finding[]; sources: string[]; evidence_tier: Tier }
export interface SeriesPoint { size_bytes: number; busbw_gbs: number; time_us: number }
export interface NcclData {
  evidence_tier: Tier;
  candidate?: { summary: Record<string, unknown>; series: SeriesPoint[] };
  baseline?: { summary: Record<string, unknown>; series: SeriesPoint[] };
  transport?: { inter_node_transport: string | null; gpudirect_rdma: boolean; nccl_version: string | null };
}
export interface GpuTelemetry { util_avg_pct: number | null; temp_max_c: number | null; sm_clock_avg_mhz: number | null;
  power_avg_w: number | null; fb_used_mib: number | null; fb_total_mib: number | null; throttle_reasons: string[];
  xid_events: number[] }
export interface Telemetry { evidence_tier: Tier; dcgm: { cluster: Record<string, number | null>;
  gpus: Record<string, GpuTelemetry> } | null }
export interface Gate { gate: string; status: "PASS" | "FAIL" | "SKIPPED" | "NOT RUN"; mandatory: boolean;
  observed: unknown; threshold: unknown; reason: string }
export interface Qualification { profile: string; decision: string; overall: string; required_tier: Tier;
  gates: Gate[]; notes: string[] }
export interface GraphNode { id: string; kind: "gpu" | "nic" | "numa"; label: string }
export interface GraphEdge { source: string; target: string; type: string; label?: string }
export interface Inventory { gpu_count: number; topology_graph: { nodes: GraphNode[]; edges: GraphEdge[] };
  gpus: { index: number; name: string; nearest_nic: string | null; nearest_nic_connection: string | null;
    numa_node: number | null; pcie_width: number | null; pcie_width_max: number | null }[] }
export interface SweepPoint { concurrency: number; output_tokens_per_s: number; e2e_p95_ms: number; ttft_p95_ms: number }
export interface Sweep { evidence_tier: Tier; note: string; baseline: SweepPoint[]; optimized: SweepPoint[] }

let mode: "live" | "static" | null = null;

async function detect(): Promise<"live" | "static"> {
  if (mode) return mode;
  try {
    const r = await fetch("/health", { signal: AbortSignal.timeout(1500) });
    const body = r.ok ? await r.json() : null;
    mode = body && body.status === "ok" ? "live" : "static";
  } catch {
    mode = "static";
  }
  return mode;
}

function staticPath(path: string): string {
  // /api/scenarios/x/diagnosis?profile=y -> demo-data/scenarios/x/diagnosis.y.json
  const [p, q] = path.replace(/^\/api\//, "").split("?");
  const profile = q ? new URLSearchParams(q).get("profile") : null;
  return `./demo-data/${p}${profile ? "." + profile : ""}.json`;
}

export async function get<T>(path: string): Promise<T> {
  const m = await detect();
  const url = m === "live" ? path : staticPath(path);
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return (await r.json()) as T;
}

export function dataMode(): string {
  return mode ?? "detecting";
}
