// Status is never color alone: dot + icon + label.
const MAP: Record<string, { color: string; icon: string }> = {
  PASS: { color: "var(--good)", icon: "✓" },
  FAIL: { color: "var(--critical)", icon: "✕" },
  SKIPPED: { color: "var(--warning)", icon: "⏭" },
  "NOT RUN": { color: "var(--muted-status)", icon: "–" },
  critical: { color: "var(--critical)", icon: "!" },
  high: { color: "var(--serious)", icon: "▲" },
  medium: { color: "var(--warning)", icon: "●" },
  low: { color: "var(--muted-status)", icon: "○" },
};

export function StatusBadge({ value }: { value: string }) {
  const s = MAP[value] ?? { color: "var(--muted-status)", icon: "?" };
  return (
    <span className="status">
      <span className="dot" style={{ background: s.color }} aria-hidden />
      <span aria-hidden>{s.icon}</span>
      {value}
    </span>
  );
}
