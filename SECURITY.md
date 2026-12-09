# Security policy

## Design guarantees
- Host and fabric diagnostics are **read-only by default**. Commands run as argv arrays (never through a
  shell), from an allowlist of executables, with timeouts. Mutating subcommands need `allow_mutation=True`
  in code **and** `GPULAB_ALLOW_MUTATION=1` in the environment.
- The API exposes privileged benchmark execution only with `GPULAB_API_TOKEN` set and a matching bearer
  token (compared in constant time). Without a token configured, those endpoints return 403.
- Kubernetes manifests and the Helm chart require a pinned image digest. Pods run as non-root where
  possible; RDMA pods request only `IPC_LOCK`.
- Captured evidence can contain hostnames, serial numbers and IP addresses. Run
  `scripts/scrub_results.py` before sharing it.

## Reporting a vulnerability
Open a private security advisory on the GitHub repository. Do not open a public issue.
