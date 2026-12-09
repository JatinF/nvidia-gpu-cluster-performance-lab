# Contributing

1. `make install`, then run `make lint test` before every PR. CI also checks coverage (85% or more), fixture
   reproducibility, the dashboard build, Helm rendering and the container.
2. **Evidence rules:** never commit numbers presented as hardware measurements unless they were produced on
   that hardware. Put validated runs under `results/hardware-validated/` with raw logs and provenance.
   Synthetic data stays `synthetic_fixture`.
3. New parsers need a fixture in `fixtures/` built from real tool output format (anonymized) and unit tests,
   including malformed input.
4. New diagnosis rules need an incident scenario in `simulation/generator.py` with its expected finding,
   and must fire only on observed evidence.
5. Never add a code path that changes hosts or clusters without the double opt-in in `execution.py`.
