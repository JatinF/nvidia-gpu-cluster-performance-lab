"""Replace host-identifying values (hostname, user paths) in committed CPU results.

Usage: python scripts/scrub_results.py results/cpu
"""
import json
import platform
import socket
import sys
from pathlib import Path

REPLACE = {socket.gethostname(): "local-dev-host", platform.node(): "local-dev-host"}


def scrub(obj):
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    if isinstance(obj, str):
        for a, b in REPLACE.items():
            if a:
                obj = obj.replace(a, b)
        if ":\\Users\\" in obj or "/Users/" in obj or "/home/" in obj:
            parts = obj.replace("\\", "/").split("/")
            if "Users" in parts:
                i = parts.index("Users")
                parts[i + 1] = "<user>"
            obj = "/".join(parts)
        return obj
    return obj


for root in sys.argv[1:]:
    for p in Path(root).rglob("*.json"):
        p.write_text(json.dumps(scrub(json.loads(p.read_text(encoding="utf-8"))), indent=2), encoding="utf-8")
        print("scrubbed", p)
