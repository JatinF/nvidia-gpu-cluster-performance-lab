import { useState } from "react";
import type { Inventory } from "../api";

const W = 640;
const H = 260;

// Connection classes ordered best -> worst, encoded as a single-hue lightness ramp (magnitude of "distance").
const RANK: Record<string, number> = { NV: 0, PIX: 1, PXB: 2, PHB: 3, NODE: 4, SYS: 5 };

/** GPU <-> NIC <-> NUMA topology. GPU-GPU NVLink edges are summarised (count) to avoid an unreadable mesh;
 *  GPU-NIC edges show the best path per GPU; the table lists every GPU's placement. */
export function Topology({ inv }: { inv: Inventory }) {
  const [hover, setHover] = useState<string | null>(null);
  const [table, setTable] = useState(false);
  const g = inv.topology_graph;
  const gpus = g.nodes.filter((n) => n.kind === "gpu");
  const nics = g.nodes.filter((n) => n.kind === "nic");
  const numas = g.nodes.filter((n) => n.kind === "numa");
  const col = (i: number, n: number) => 40 + (i + 0.5) * ((W - 80) / Math.max(n, 1));
  const pos: Record<string, [number, number]> = {};
  numas.forEach((n, i) => (pos[n.id] = [col(i, numas.length), 30]));
  gpus.forEach((n, i) => (pos[n.id] = [col(i, gpus.length), 130]));
  nics.forEach((n, i) => (pos[n.id] = [col(i, nics.length), 225]));
  const nicEdges = inv.gpus.map((gp) => {
    const nicNode = nics.find((n) => n.label === gp.nearest_nic);
    return nicNode ? { source: `GPU${gp.index}`, target: nicNode.id, type: gp.nearest_nic_connection ?? "?" } : null;
  }).filter(Boolean) as { source: string; target: string; type: string }[];
  const aff = g.edges.filter((e) => e.type === "AFFINITY");
  const nv = g.edges.filter((e) => e.type === "NV");
  const color = (t: string) => {
    const r = RANK[t] ?? 5;
    return r <= 1 ? "var(--seq-high)" : r <= 3 ? "var(--series-1)" : "var(--critical)";
  };
  const active = (e: { source: string; target: string }) => hover === null || e.source === hover || e.target === hover;

  return (
    <div className="chart">
      <button className="toggle" onClick={() => setTable(!table)}>{table ? "Graph" : "Table"}</button>
      <div className="legend">
        <span><span className="swatch" style={{ background: "var(--seq-high)" }} />PIX / NVLink (local)</span>
        <span><span className="swatch" style={{ background: "var(--series-1)" }} />PXB / PHB</span>
        <span><span className="swatch" style={{ background: "var(--critical)" }} />NODE / SYS (remote) ⚠</span>
        <span>{nv.length} NVLink GPU pairs</span>
      </div>
      {table ? (
        <table><thead><tr><th>GPU</th><th>Model</th><th>NUMA</th><th>Nearest NIC</th><th>Path</th><th>PCIe</th></tr></thead>
          <tbody>{inv.gpus.map((gp) => (
            <tr key={gp.index}><td>GPU{gp.index}</td><td>{gp.name}</td><td>{gp.numa_node ?? "-"}</td>
              <td>{gp.nearest_nic ?? "-"}</td><td>{gp.nearest_nic_connection ?? "-"}</td>
              <td>x{gp.pcie_width ?? "?"}{gp.pcie_width !== gp.pcie_width_max ? ` (max x${gp.pcie_width_max}) ⚠` : ""}</td></tr>
          ))}</tbody></table>
      ) : (
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="GPU, NIC and NUMA topology">
          {aff.map((e) => pos[e.source] && pos[e.target] && (
            <line key={e.source + e.target} x1={pos[e.source][0]} y1={pos[e.source][1]} x2={pos[e.target][0]}
              y2={pos[e.target][1]} stroke="var(--axis)" strokeWidth={1} opacity={active(e) ? 1 : 0.2} />
          ))}
          {nicEdges.map((e) => pos[e.source] && pos[e.target] && (
            <g key={e.source + e.target} opacity={active(e) ? 1 : 0.2}>
              <line x1={pos[e.source][0]} y1={pos[e.source][1]} x2={pos[e.target][0]} y2={pos[e.target][1]}
                stroke={color(e.type)} strokeWidth={2} strokeDasharray={RANK[e.type] >= 4 ? "5 3" : undefined} />
              <text x={(pos[e.source][0] + pos[e.target][0]) / 2 + 4} y={(pos[e.source][1] + pos[e.target][1]) / 2}>
                {e.type}</text>
            </g>
          ))}
          {[...numas, ...gpus, ...nics].map((n) => {
            const [x, y] = pos[n.id];
            const w = n.kind === "numa" ? 110 : 60;
            return (
              <g key={n.id} tabIndex={0} onPointerEnter={() => setHover(n.id)} onPointerLeave={() => setHover(null)}
                onFocus={() => setHover(n.id)} onBlur={() => setHover(null)}>
                <rect x={x - w / 2} y={y - 14} width={w} height={28} rx={6} fill="var(--surface-1)"
                  stroke={hover === n.id ? "var(--text-primary)" : "var(--axis)"} strokeWidth={hover === n.id ? 2 : 1} />
                <text x={x} y={y + 4} textAnchor="middle" className="direct">{n.label}</text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
