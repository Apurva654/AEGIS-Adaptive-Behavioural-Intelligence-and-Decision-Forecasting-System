# CERT-shaped simulation

`aegis.simulate.cert.simulate_cert` creates deterministic synthetic CSVs with the same event headers as CERT r4.2. It also writes `users.csv`, `labels.csv`, and `simulation_metadata.json`. Every simulator-owned metadata and label record is tagged `dataset=simulated`; the five raw event CSVs intentionally retain the exact CERT headers so `CertAdapter` can read them.

Example:

```python
from aegis.simulate.cert import simulate_cert

simulate_cert("data/raw/simulated", seed=17, users=30, days=30, attacks=True)
simulate_cert("data/raw/simulated_no_attack", seed=17, users=30, days=30, attacks=False)
```

The three default injected scenarios are `fast_loud`, `slow_weeks`, and `inside_hours`. Their parameters are serialized in `labels.csv`. The optional suspicious-account scenario is explicitly disabled because CERT `logon.csv` only supports `Logon` and `Logoff`, not failed-logon activity. These files are for pipeline testing and stealth sweeps only and must never be described as CERT results.

