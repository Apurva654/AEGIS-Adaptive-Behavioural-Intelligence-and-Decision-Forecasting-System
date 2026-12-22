# B4 Temporal Graph Features

B4 builds a typed bipartite graph between CERT users and PCs. Logon, device, and file rows are separate edge types. CERT r4.2 has no physical removable-device identifier: `device.csv` contains `id,date,user,pc,activity`, and `id` identifies an event row, not a device. B4 does not create user-device relationships.

## Features

For each user-day, B4 counts current-day user-PC relationships and source-typed logon, device, and file events. It also computes:

- New-pair count and event count: the pair has zero prior events.
- New typed-edge count: the user-PC/source edge has zero prior events.
- Rare-pair event count: a seen user-PC pair has exactly one prior event.
- Smoothed pair rarity: `-log((n+1)/(N+K))`, where `n` is prior pair-event count, `N` is prior total user-PC event count for that user, and `K` is the prior number of distinct PCs. An unseen user receives rarity zero and an unseen-user indicator.
- Temporal change: `log1p(current-day pair count) - log1p(prior mean daily pair count)`. The mean is prior pair count divided by eligible active user-days for that user.

Training examples use strict prior-day prefixes for graph statistics; each day is added only after its feature row is computed. Validation and test use the frozen graph from all eligible training events. Current-day held-out events contribute to their own daily counts only.

## Leakage and fitting

B4 reuses corrected B1's split boundaries and verifies the exact 919 training exclusions against the corrected B1 `(source, raw_id)` sidecar. It validates the matched user and timestamp. Excluded training events are removed before feature aggregation; mixed user-days are rebuilt from eligible events and fully excluded days are omitted. Validation and test events remain available for scoring. Answer annotations are joined only after scoring to measure coverage.

Two CPU Isolation Forest models are fit on eligible training user-days only: graph features alone, and the B3 feature vector plus graph features. Both use seed 17, 100 estimators, `contamination=auto`, and `n_jobs=1`. Scores are `-score_samples`, so higher means more anomalous.

## Evaluation

Both B4 variants are compared with the existing B3 baseline on identical validation and test user-days at fixed top 1%, 5%, and 10% budgets. Coverage counts exact annotated-observable user-days. Answer details are incomplete and do not define exhaustive negative labels; B4 does not report precision, recall, specificity, or insider-threat detection accuracy.

## Limitations

There is no device identifier, so user-removable-device relationships cannot be measured. Repeated file events can dominate pair counts. The rare threshold is fixed at one prior event and has not been label-tuned. Training-prefix features and frozen held-out graph statistics may flag legitimate PC changes. Coverage differences are exploratory and do not establish operational value.
