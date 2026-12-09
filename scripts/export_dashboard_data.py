"""Export the API's synthetic-scenario responses as static JSON so the dashboard build works without a
running API (dashboard/public/demo-data). Everything exported is synthetic_fixture data."""
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from gpu_performance_lab.api.app import app
from gpu_performance_lab.simulation.generator import SCENARIOS

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "dashboard/public/demo-data")
c = TestClient(app)


def save(rel: str, data) -> None:
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


save("scenarios.json", c.get("/api/scenarios").json())
save("inference/simulated-sweep.json", c.get("/api/inference/simulated-sweep").json())
for n in SCENARIOS:
    for part in ("diagnosis", "nccl", "telemetry", "inventory"):
        save(f"scenarios/{n}/{part}.json", c.get(f"/api/scenarios/{n}/{part}").json())
    for prof in ("cpu-simulation", "h100-reference"):
        save(f"scenarios/{n}/qualification.{prof}.json",
             c.get(f"/api/scenarios/{n}/qualification?profile={prof}").json())
print("exported to", OUT)
