import { useEffect, useState } from "react";
import { dataMode, get } from "./api";
import type { Diagnosis, Inventory, NcclData, Qualification, Scenario, Sweep, Telemetry } from "./api";
import { BarChart } from "./components/BarChart";
import { LineChart } from "./components/LineChart";
import { StatusBadge } from "./components/Status";
import { Topology } from "./components/Topology";

const PROFILES = ["cpu-simulation", "h100-reference"];

function fmtBytes(b: number): string {
  const u = ["B", "K", "M", "G"];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return `${b % 1 ? b.toFixed(1) : b}${u[i]}`;
}

interface View { diag: Diagnosis; nccl: NcclData; tel: Telemetry; inv: Inventory; qual: Qualification }

export function App() {
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [scenario, setScenario] = useState("rdma-fallback");
  const [profile, setProfile] = useState(PROFILES[0]);
  const [view, setView] = useState<View | null>(null);
  const [sweep, setSweep] = useState<Sweep | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    get<Scenario[]>("/api/scenarios").then(setScenarios).catch((e) => setError(String(e)));
    get<Sweep>("/api/inference/simulated-sweep").then(setSweep).catch(() => undefined);
  }, []);

  useEffect(() => {
    setLoading(true);
    const base = `/api/scenarios/${scenario}`;
    Promise.all([
      get<Diagnosis>(`${base}/diagnosis`), get<NcclData>(`${base}/nccl`), get<Telemetry>(`${base}/telemetry`),
      get<Inventory>(`${base}/inventory`), get<Qualification>(`${base}/qualification?profile=${profile}`),
    ]).then(([diag, nccl, tel, inv, qual]) => { setView({ diag, nccl, tel, inv, qual }); setError(null); })
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));
  }, [scenario, profile]);

  const tier = view?.diag.evidence_tier ?? "synthetic_fixture";
  const gpuEntries = Object.entries(view?.tel.dcgm?.gpus ?? {});
  const cluster = view?.tel.dcgm?.cluster ?? {};
  const cand = view?.nccl.candidate;

  return (
    <>
      <header>
        <h1>GPU Cluster Performance Lab</h1>
        <p>Qualification, NCCL/fabric diagnostics and root-cause analysis. By Jatinder Singh. Independent project; not affiliated with NVIDIA.</p>
      </header>
      <div className="filters">
        <label>Scenario
          <select value={scenario} onChange={(e) => setScenario(e.target.value)}>
            {scenarios.map((s) => <option key={s.name} value={s.name}>{s.name}</option>)}
          </select>
        </label>
        <label>Qualification profile
          <select value={profile} onChange={(e) => setProfile(e.target.value)}>
            {PROFILES.map((p) => <option key={p}>{p}</option>)}
          </select>
        </label>
        <span style={{ color: "var(--text-secondary)", fontSize: 12 }}>data: {dataMode()}</span>
      </div>
      <div className="banner">
        <b>Evidence tier: {tier}.</b>{" "}
        {tier === "synthetic_fixture"
          ? "Every number on this page comes from deterministic synthetic fixtures that reproduce real tool output formats. They are not GPU, NCCL or fabric measurements."
          : "Measured data."}
        {" "}{scenarios.find((s) => s.name === scenario)?.title}
      </div>
      {error && <div className="banner">Could not load data: {error}</div>}
      {view && (
        <main style={{ opacity: loading ? 0.5 : 1 }}>
          <div className="card tile span-3"><div className="label">Qualification ({profile})</div>
            <div className="value" style={{ fontSize: 18 }}>{view.qual.decision}</div>
            <StatusBadge value={view.qual.overall} /></div>
          <div className="card tile span-3"><div className="label">Primary finding</div>
            <div className="value" style={{ fontSize: 20 }}>{view.diag.primary ?? "None"}</div>
            <div className="label">{view.diag.findings.length} finding(s)</div></div>
          <div className="card tile span-3"><div className="label">NCCL all_reduce busbw (largest message)</div>
            <div className="value">{cand ? `${Number(cand.summary.large_msg_busbw_gbs).toFixed(1)} GB/s` : "-"}</div>
            <div className="label">transport: {view.nccl.transport?.inter_node_transport ?? "n/a"}</div></div>
          <div className="card tile span-3"><div className="label">Mean GPU utilization</div>
            <div className="value">{cluster.util_mean_pct != null ? `${cluster.util_mean_pct}%` : "-"}</div>
            <div className="label">{cluster.gpus ?? 0} GPUs, {cluster.scrapes ?? 0} DCGM scrapes</div></div>

          <section className="card span-8">
            <h2>NCCL all_reduce bus bandwidth vs message size</h2>
            <div className="sub">nccl-tests out-of-place busbw · {tier}</div>
            <LineChart logX xLabel="message size" yLabel="GB/s" formatX={fmtBytes}
              series={[
                { name: "baseline", color: "var(--series-1)",
                  points: (view.nccl.baseline?.series ?? []).map((p) => ({ x: p.size_bytes, y: p.busbw_gbs })) },
                { name: "candidate", color: "var(--series-2)",
                  points: (cand?.series ?? []).map((p) => ({ x: p.size_bytes, y: p.busbw_gbs })) },
              ]} />
          </section>
          <section className="card span-4">
            <h2>Per-GPU utilization</h2>
            <div className="sub">DCGM_FI_DEV_GPU_UTIL average · {tier}</div>
            <BarChart unit="%" data={gpuEntries.map(([k, g]) => ({
              label: `GPU${k.split("/").pop()}`, value: g.util_avg_pct ?? 0,
              note: [g.temp_max_c != null ? `${g.temp_max_c}°C` : "", g.sm_clock_avg_mhz ? `${g.sm_clock_avg_mhz} MHz` : "",
                g.throttle_reasons.join(", "), g.xid_events.length ? `XID ${g.xid_events.join(",")}` : ""]
                .filter(Boolean).join(" · "),
            }))} />
          </section>

          <section className="card span-6">
            <h2>Root-cause analysis</h2>
            <div className="sub">Deterministic rules over parsed evidence · sources: {view.diag.sources.join(", ")}</div>
            {view.diag.findings.length === 0 && <div className="empty">No findings: all rules quiet.</div>}
            {view.diag.findings.map((f) => (
              <div key={f.incident_id} className={`finding${f.explained_by ? " symptom" : ""}`}>
                <h3>{f.incident_id}: {f.candidate_root_cause}</h3>
                <div className="meta"><StatusBadge value={f.severity} /> · confidence {f.confidence} · {f.symptom}
                  {f.explained_by ? ` · symptom of ${f.explained_by.join(", ")}` : ""}</div>
                <ul>{f.evidence.map((e) => <li key={e}>{e}</li>)}</ul>
                {!f.explained_by && <div className="meta">Validate first: {f.recommended_validation[0]}</div>}
              </div>
            ))}
          </section>
          <section className="card span-6">
            <h2>Qualification gates</h2>
            <div className="sub">Profile {view.qual.profile} requires {view.qual.required_tier}. Skipped or not-run gates never count as passed.</div>
            <table>
              <thead><tr><th>Gate</th><th>Status</th><th className="num">Observed</th><th className="num">Threshold</th></tr></thead>
              <tbody>{view.qual.gates.map((g) => (
                <tr key={g.gate} title={g.reason}><td>{g.gate}{g.mandatory ? "" : " (advisory)"}</td>
                  <td><StatusBadge value={g.status} /></td>
                  <td className="num">{g.observed == null ? "-" : String(g.observed)}</td>
                  <td className="num">{g.threshold == null ? "-" : String(g.threshold)}</td></tr>
              ))}</tbody>
            </table>
            {view.qual.notes.map((n) => <p key={n} className="sub">{n}</p>)}
          </section>

          <section className="card span-6">
            <h2>GPU / NIC / NUMA topology</h2>
            <div className="sub">From nvidia-smi topo -m · hover a node to isolate its paths</div>
            <Topology inv={view.inv} />
          </section>
          <section className="card span-6">
            <h2>Inference: P95 latency vs output throughput</h2>
            <div className="sub">{sweep ? `${sweep.note} · ${sweep.evidence_tier}` : "loading"}</div>
            {sweep && (
              <LineChart xLabel="output tokens/s" yLabel="P95 e2e latency (ms)" formatX={(x) => x.toFixed(0)}
                formatY={(y) => y.toFixed(0)}
                series={[
                  { name: "baseline", color: "var(--series-1)",
                    points: sweep.baseline.map((p) => ({ x: Math.round(p.output_tokens_per_s), y: p.e2e_p95_ms })) },
                  { name: "optimized", color: "var(--series-2)",
                    points: sweep.optimized.map((p) => ({ x: Math.round(p.output_tokens_per_s), y: p.e2e_p95_ms })) },
                ]} />
            )}
          </section>
        </main>
      )}
      <footer>Thresholds are project acceptance criteria, not vendor certification standards.</footer>
    </>
  );
}
