# AEGIS prototype

AEGIS is an offline early-warning triage foundation for security analysts. It produces behaviour scores and evidence for human review; scores do not establish guilt, and a human analyst decides what to do.

## Quick start

```text
make setup
make mock
make test
```

The mock generator creates deterministic artifacts under `artifacts/` using `configs/default.yaml`. It is labeled `MOCK`/`mock` and is only for UI and pipeline development. The data contract is in [docs/CONTRACT.md](docs/CONTRACT.md).

For synthetic CERT-shaped CSVs, use `make simulate` or see [docs/SIMULATION.md](docs/SIMULATION.md). Simulation outputs are tagged `simulated` and are never CERT results.

For the trained CERT r4.2 integration and held-out evaluation commands, see [docs/INTEGRATION.md](docs/INTEGRATION.md). These outputs are kept separately from the demo artifacts under `artifacts/`.

