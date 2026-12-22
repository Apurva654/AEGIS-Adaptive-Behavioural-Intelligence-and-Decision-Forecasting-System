# B1 sequence baselines

`aegis.models.frequency_models.FrequencyModel` implements global and per-entity
add-k frequency baselines. `aegis.models.markov_models.MarkovModel` implements
order-one and order-two models. Both satisfy the existing `SequenceModel`
interface. Per-entity prediction is available through the optional
`predict_next_for_entity(sequence, entity_id)` method. A new entity falls back to
the global training frequency distribution.

All models require a token frame with `entity_id`, `token_id`, `ts`, and `split`
and fit only rows whose split is `train`. Markov counts are maintained per entity;
no transition is formed across entities or split boundaries. The order-two model
falls back to that entity's order-one transition, then its smoothed frequency
distribution, then global frequency for an unseen entity. Unseen token IDs in
contexts map to the trained `<UNK>` ID when available (otherwise the lowest
training ID). Add-k smoothing gives every training vocabulary ID nonzero mass.

Run the full B1 pipeline with:

```powershell
python -m aegis.models.run_b1
```

It trains all four models and writes dataset-tagged JSON artifacts to
`artifacts/models/{global_frequency,per_entity_frequency,markov_order_1,markov_order_2}.json`.
The JSON payload has `dataset`, `model`, `config`, `vocabulary`, and model count
fields. The order-two Markov model is the default scorer; change `scoring_model`
when calling `run_b1` to use another model. The selected model writes canonical
`scores_event.parquet` and `forecasts.parquet` files with the exact columns in
`docs/CONTRACT.md`, plus parquet `dataset` metadata. Forecasts contain the top
three ranked token strings for each scored token timestamp. Event surprise is
`-log(p_actual)`; probabilities are computed before the current token is added to
the within-entity, within-split context. The training portion is in-sample,
while validation/test rows are scored with training-fitted models.

These artifacts are model outputs, not evidence of CERT performance. The bundled
mock data is only for pipeline and unit-test validation.
