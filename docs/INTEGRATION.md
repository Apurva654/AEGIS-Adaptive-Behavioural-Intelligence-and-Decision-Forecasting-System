# CERT r4.2 integration (I1/I2)

The integrated pipeline consumes the immutable corrected B1, B2, B3, and B4 outputs. It does not refit any model. Inputs are only CERT r4.2 logon, device, and file logs; this checkout has no HTTP or email inputs.

## Commands

From the project root:

```powershell
python -m aegis.integration
python -m aegis.evaluation.run_integration
python -m pytest -q
streamlit run app/main.py
```

The first command creates `artifacts/results/integration_i1/`, including ten row-traceable evidence examples from top-ranked held-out user-days in `evidence_examples.json`. It refuses to replace a non-empty integration directory. To intentionally regenerate it after reviewing existing outputs, run:

```powershell
python -c "from aegis.integration import run_integration; run_integration(overwrite=True)"
```

The second command reads I1 tables and writes `artifacts/results/integration_i2/evaluation_report.json` and `evaluation_summary.md`. The report uses held-out test user-days and answer labels only at the evaluation boundary. The dashboard selects actual integrated CERT tables when `CERT r4.2` is selected; mock/simulated sources remain explicitly marked as demo data.

## Integration rules and limits

- Corrected B1 retains the chronological split boundaries and exact 919 annotated training-event exclusions. B1 tokens and B2/B3/B4 reports are checked before assembly.
- B2 GRU test forecasts and event scores are reused as trained. Event scores align by `(entity_id, ts, token_id)`; several CERT events can share `(entity_id, ts)`.
- The canonical forecast table has no event ID. For duplicate entity/timestamp rows, forecast probabilities are averaged by candidate token and re-ranked to avoid duplicate contract ranks. This means actual-target forecast accuracy, NLL, and calibration are reported unavailable for this integrated canonical table.
- Daily sequence scores are mean event surprise. Daily anomaly scores come from B3-plus-graph B4. Each component is converted to an empirical percentile rank separately within validation and test; the registered risk combiner averages those ranks. The result is behavioural prioritisation, not a wrongdoing probability.
- B4's measured comparison against B3 remains in `artifacts/results/b4_temporal_graph_integration/evaluation_report.json`. The integrated choice of B3-plus-graph does not imply consistent gains.
- Answer intervals are not model inputs. CERT answer detail coverage is incomplete and is not an exhaustive set of negative examples.

