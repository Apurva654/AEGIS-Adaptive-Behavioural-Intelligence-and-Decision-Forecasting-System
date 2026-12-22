# AEGIS three-minute demo

This demo uses the prepared offline artifacts under `artifacts/`. It never calls a network service at runtime.

## Start

```bash
make app
```

Open the local Streamlit URL.

## Three-minute script

1. **0:00–0:30 — Overview**
   - Point out the dataset badge and offline analyst-console framing.
   - Show the situation snapshot and explain that scores describe behaviour, not guilt.

2. **0:30–1:15 — Risk Ranking**
   - Sort or inspect the highest-ranked user-days.
   - Open a user timeline and call out event context, after-hours activity, and the human-review requirement.

3. **1:15–2:15 — Live Replay**
   - Open Live Replay.
   - Click **Demo mode** / **Jump to prepared case** when a prepared test-period case exists.
   - Click **Play**, adjust speed, and point out the live alert feed, fixed stored risk gauge, and selected-user last-20-event buffer.
   - Explain that the replay does not retrain or update the model online.

4. **2:15–3:00 — Methodology and Limits**
   - Show the pipeline diagram and evaluation charts read from `artifacts/results.json`.
   - Close with synthetic data, dense scenarios, few test-period insiders, false positives, and cold-start limitations.

If no test-period events exist in the current artifacts, Live Replay will state that honestly and the demo should use the Overview, Risk Ranking, and Methodology pages instead.

