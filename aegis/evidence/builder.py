"""Traceable analyst evidence assembled from AEGIS artifact rows."""

from __future__ import annotations

import json
from typing import Any, Mapping

import pandas as pd

from aegis.core.interfaces import EvidenceBuilder
from aegis.core.registry import Registry


class BehavioralEvidenceBuilder(EvidenceBuilder):
    """Build row-linked evidence from canonical event and forecast artifacts.

    ``scores`` is a mapping containing ``events`` and optional ``scores_day``,
    ``scores_event``, ``tokens``, ``day``, ``b3_user_day`` and ``results``.
    Each sentence returned by this builder is backed by source rows or is an
    explicit uncertainty/caveat statement.
    """

    def __init__(self, last_n: int = 10) -> None:
        if last_n < 1:
            raise ValueError("last_n must be positive")
        self.last_n = last_n

    def build(self, entity_id: str, scores: Any, forecasts: Any) -> Mapping[str, Any]:
        bundle = scores if isinstance(scores, Mapping) else {"scores_day": scores}
        events = _frame(bundle.get("events"))
        if not {"ts", "entity_id", "source", "activity"}.issubset(events.columns):
            raise ValueError("Evidence requires events with ts, entity_id, source, and activity columns")
        events = events.copy()
        events["ts"] = pd.to_datetime(events["ts"], utc=True, errors="coerce")
        events["entity_id"] = events["entity_id"].astype(str)
        events = events.dropna(subset=["ts"])
        day = _utc_day(bundle.get("day"))
        if day is None:
            day_scores = _frame(bundle.get("scores_day"))
            if {"entity_id", "day"}.issubset(day_scores.columns):
                matching = day_scores[day_scores["entity_id"].astype(str).eq(str(entity_id))]
                if not matching.empty:
                    day = _utc_day(matching["day"].max())
        if day is None:
            raise ValueError("Evidence requires a selected UTC user-day in scores['day']")

        user_events = events[events["entity_id"].eq(str(entity_id))].sort_values("ts", kind="mergesort")
        day_events = user_events[user_events["ts"].dt.floor("D").eq(day)]
        if day_events.empty:
            raise ValueError(f"No canonical event rows found for {entity_id} on {day.date().isoformat()}")

        scores_event = _frame(bundle.get("scores_event"))
        if {"ts", "entity_id", "surprise"}.issubset(scores_event.columns):
            scored = scores_event.copy()
            scored["ts"] = pd.to_datetime(scored["ts"], utc=True, errors="coerce")
            scored["entity_id"] = scored["entity_id"].astype(str)
            scored = scored[
                scored["entity_id"].eq(str(entity_id))
                & scored["ts"].dt.floor("D").eq(day)
            ].dropna(subset=["ts"])
        else:
            scored = pd.DataFrame()

        if not scored.empty:
            moment_ts = pd.Timestamp(scored.sort_values("surprise", ascending=False, kind="mergesort").iloc[0]["ts"])
            moment_basis = "highest event surprise in scores_event for this user-day"
        else:
            moment_ts = pd.Timestamp(day_events["ts"].max())
            moment_basis = "last observed event timestamp on this user-day; no event-level anomaly timestamp was available"
        moment_row = day_events[day_events["ts"].eq(moment_ts)]
        if moment_row.empty:
            moment_row = day_events[day_events["ts"].le(moment_ts)].tail(1)
        if moment_row.empty:
            raise ValueError("Could not trace the selected flagged moment to an event row")
        moment = moment_row.iloc[-1]
        history = user_events[user_events["ts"].lt(moment_ts)].tail(self.last_n)
        role, role_source = _role_for_entity(events, str(entity_id))
        peer_events = _role_peers(events, role, str(entity_id), moment_ts) if role else events.iloc[0:0]
        user_history = user_events[user_events["ts"].lt(moment_ts)]

        evidence_events = []
        for row in history.to_dict("records"):
            event_type = _event_type(row)
            own_count = sum(_event_type(item) == event_type for item in user_history.to_dict("records"))
            peer_count = sum(_event_type(item) == event_type for item in peer_events.to_dict("records"))
            evidence_events.append(_event_evidence(row, own_count, len(user_history), peer_count, len(peer_events), role))
        current_type = _event_type(moment.to_dict())
        current_own_count = sum(_event_type(item) == current_type for item in user_history.to_dict("records"))
        current_peer_count = sum(_event_type(item) == current_type for item in peer_events.to_dict("records"))
        flagged_event = _event_evidence(
            moment.to_dict(), current_own_count, len(user_history), current_peer_count, len(peer_events), role
        )
        flagged_event["moment_basis"] = moment_basis

        forecast_rows = _matching_forecasts(forecasts, str(entity_id), moment_ts)
        top_forecasts = []
        if not forecast_rows.empty:
            forecast_rows = forecast_rows.sort_values("rank", kind="mergesort").head(3)
            top_forecasts = [
                {"rank": int(row.rank), "token_str": str(row.token_str), "prob": float(row.prob), "ref": f"forecasts.parquet rank={int(row.rank)} at {moment_ts.isoformat()}"}
                for row in forecast_rows.itertuples()
            ]

        actual = _actual_probability(bundle, str(entity_id), moment_ts, top_forecasts)
        reasons = _plain_reasons(bundle, flagged_event, history, str(entity_id), day)
        suggested_check = _suggested_check(user_events[user_events["ts"].dt.floor("D").eq(day)], day, str(entity_id))
        calibration_note = _calibration_note(bundle.get("results"))
        return {
            "entity_id": str(entity_id),
            "day": day.isoformat(),
            "flagged_moment": {
                "ts": moment_ts.isoformat(),
                "source": str(moment.get("source", "unknown")),
                "activity": str(moment.get("activity", "unknown")),
                "host": str(moment.get("host", "")),
                "basis": moment_basis,
                "ref": f"events.parquet entity_id={entity_id}, ts={moment_ts.isoformat()}",
            },
            "last_events_before_moment": evidence_events,
            "flagged_event": flagged_event,
            "peer_comparison": {
                "status": "computed" if role else "unavailable",
                "peer_basis": f"same role: {role}" if role else "No role was present in attrs; no peer cluster field exists in the contract.",
                "role_source": role_source,
                "peer_events_before_moment": len(peer_events),
            },
            "top_forecasts": top_forecasts,
            "actual_probability": actual,
            "reasons": reasons,
            "suggested_check": suggested_check,
            "calibration_note": calibration_note,
            "uncertainty_note": (
                "Evidence is limited to the loaded artifact rows and selected date. A daily anomaly may not identify a causal event; "
                "the moment is selected by the documented rule above. Missing peers or forecasts are reported as unavailable."
            ),
            "caveat": "Anomalies are not attacks. These signals support analyst triage and require human review.",
        }


def _frame(value: Any) -> pd.DataFrame:
    return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()


def _utc_day(value: Any) -> pd.Timestamp | None:
    if value is None or pd.isna(value):
        return None
    timestamp = pd.Timestamp(value)
    timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    return timestamp.floor("D")


def _attrs(value: Any) -> dict[str, Any]:
    try:
        decoded = json.loads(str(value))
        return decoded if isinstance(decoded, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _role_for_entity(events: pd.DataFrame, entity_id: str) -> tuple[str | None, str | None]:
    rows = events[events["entity_id"].eq(entity_id)]
    for value in rows.get("attrs", pd.Series(dtype=object)).dropna():
        role = _attrs(value).get("role")
        if role:
            return str(role), "events.parquet attrs.role"
    return None, None


def _role_peers(events: pd.DataFrame, role: str, entity_id: str, before: pd.Timestamp) -> pd.DataFrame:
    peers = events[~events["entity_id"].eq(entity_id) & events["ts"].lt(before)].copy()
    if "attrs" not in peers:
        return peers.iloc[0:0]
    return peers[peers["attrs"].map(lambda value: str(_attrs(value).get("role", "")) == role)]


def _event_type(row: Mapping[str, Any]) -> tuple[str, str]:
    return str(row.get("source", "unknown")), str(row.get("activity", "unknown"))


def _event_evidence(row: Mapping[str, Any], own_count: int, own_total: int, peer_count: int, peer_total: int, role: str | None) -> dict[str, Any]:
    own_rate = own_count / own_total if own_total else None
    peer_rate = peer_count / peer_total if peer_total else None
    return {
        "ts": pd.Timestamp(row["ts"]).isoformat(),
        "source": str(row.get("source", "unknown")),
        "activity": str(row.get("activity", "unknown")),
        "host": str(row.get("host", "")),
        "attrs": str(row.get("attrs", "{}")),
        "user_frequency": {"count_before_moment": own_count, "total_before_moment": own_total, "rate": own_rate},
        "peer_frequency": {"role": role, "count_before_moment": peer_count, "total_before_moment": peer_total, "rate": peer_rate},
        "ref": f"events.parquet entity_id={row.get('entity_id')} ts={pd.Timestamp(row['ts']).isoformat()}",
    }


def _matching_forecasts(forecasts: Any, entity_id: str, moment_ts: pd.Timestamp) -> pd.DataFrame:
    frame = _frame(forecasts)
    required = {"entity_id", "ts", "rank", "token_str", "prob"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="coerce")
    frame["entity_id"] = frame["entity_id"].astype(str)
    frame["prob"] = pd.to_numeric(frame["prob"], errors="coerce")
    return frame[frame["entity_id"].eq(entity_id) & frame["ts"].eq(moment_ts)].dropna(subset=["prob"])


def _actual_probability(bundle: Mapping[str, Any], entity_id: str, moment_ts: pd.Timestamp, top_forecasts: list[dict[str, Any]]) -> dict[str, Any]:
    actual_token = None
    tokens = _frame(bundle.get("tokens"))
    if {"entity_id", "ts", "token_str"}.issubset(tokens.columns):
        tokens["ts"] = pd.to_datetime(tokens["ts"], utc=True, errors="coerce")
        match = tokens[tokens["entity_id"].astype(str).eq(entity_id) & tokens["ts"].eq(moment_ts)]
        if len(match) == 1:
            actual_token = str(match.iloc[0]["token_str"])
    event_scores = _frame(bundle.get("scores_event"))
    probability = None
    probability_source = None
    if {"entity_id", "ts", "p_actual"}.issubset(event_scores.columns):
        event_scores["ts"] = pd.to_datetime(event_scores["ts"], utc=True, errors="coerce")
        match = event_scores[event_scores["entity_id"].astype(str).eq(entity_id) & event_scores["ts"].eq(moment_ts)]
        if len(match) > 1:
            return {"status": "unavailable", "reason": "Multiple scored events share this entity and timestamp; the canonical schema has no event ID to select one actual token."}
        if len(match) == 1 and pd.notna(match.iloc[0]["p_actual"]):
            probability = float(match.iloc[0]["p_actual"])
            probability_source = f"scores_event.parquet p_actual at entity_id={entity_id}, ts={moment_ts.isoformat()}"
    if probability is None and actual_token is not None:
        probability = next((item["prob"] for item in top_forecasts if item["token_str"] == actual_token), None)
        if probability is not None:
            probability_source = f"forecasts.parquet row matching actual token {actual_token!r} at {moment_ts.isoformat()}"
    if probability is None:
        return {"status": "unavailable", "reason": "No p_actual row or matching actual token probability was present for the flagged moment."}
    return {
        "status": "available",
        "token_str": actual_token,
        "prob": probability,
        "ref": probability_source,
    }


def _plain_reasons(bundle: Mapping[str, Any], flagged: Mapping[str, Any], history: pd.DataFrame, entity_id: str, day: pd.Timestamp) -> list[dict[str, Any]]:
    reasons = []
    day_scores = _frame(bundle.get("scores_day"))
    if {"entity_id", "day", "top_reason"}.issubset(day_scores.columns):
        day_scores["day"] = pd.to_datetime(day_scores["day"], utc=True, errors="coerce").dt.floor("D")
        match = day_scores[day_scores["entity_id"].astype(str).eq(entity_id) & day_scores["day"].eq(day)]
        if not match.empty and pd.notna(match.iloc[0]["top_reason"]):
            reasons.append({"text": f"The daily score artifact lists “{match.iloc[0]['top_reason']}” as the top reason.", "ref": "scores_day.parquet top_reason"})
    b3 = bundle.get("b3_user_day")
    if isinstance(b3, Mapping):
        for field, label in (
            ("after_hours_logons", "logons outside 06:00–18:00 UTC"),
            ("file_activity_count", "file activity records"),
            ("device_connection_count", "device connection records"),
            ("distinct_pcs", "distinct hosts"),
        ):
            if field in b3 and pd.notna(b3[field]) and float(b3[field]) > 0:
                reasons.append({"text": f"The B3 user-day row records {int(b3[field])} {label}.", "ref": f"B3 ranked user-day {field}"})
    own = flagged["user_frequency"]
    if own["total_before_moment"]:
        rate = 100 * own["rate"]
        reasons.append({"text": f"This source/activity appears in {own['count_before_moment']} of {own['total_before_moment']} earlier events for this user ({rate:.1f}%).", "ref": flagged["ref"]})
    if history.empty:
        reasons.append({"text": "No earlier event rows were available before the selected moment.", "ref": flagged["ref"]})
    return reasons


def _suggested_check(day_events: pd.DataFrame, day: pd.Timestamp, entity_id: str) -> dict[str, Any]:
    removable = day_events[
        day_events["source"].astype(str).str.casefold().eq("file")
        | day_events["activity"].astype(str).str.casefold().str.contains("copy_removable", na=False)
    ].copy()
    if not removable.empty:
        removable["ts"] = pd.to_datetime(removable["ts"], utc=True, errors="coerce")
        late = removable[removable["ts"].dt.hour.ge(22)]
        if not late.empty:
            dates = sorted(late["ts"].dt.strftime("%Y-%m-%d").unique())
            return {
                "text": f"Review removable-media file activity recorded at or after 22:00 UTC on {', '.join(dates)}.",
                "refs": [f"events.parquet row at {value.isoformat()}" for value in late["ts"]],
            }
        return {"text": f"Review the {len(removable)} file/removable-media event(s) recorded on {day.date().isoformat()}.", "refs": ["events.parquet source/activity rows"]}
    hosts = sorted(value for value in day_events.get("host", pd.Series(dtype=str)).dropna().astype(str).unique() if value)
    host_note = f" on host(s) {', '.join(hosts)}" if hosts else ""
    return {
        "text": f"Review the {len(day_events)} observed event(s){host_note} on {day.date().isoformat()} against the user’s expected duties.",
        "refs": [
            f"events.parquet entity_id={entity_id}, ts={pd.Timestamp(value).isoformat()}"
            for value in day_events["ts"]
        ],
    }


def _calibration_note(results: Any) -> str:
    if not isinstance(results, Mapping):
        return "No forecast calibration summary was provided. Forecast bars show probabilities stored in forecasts.parquet, not independently calibrated values."
    calibration = results.get("forecast_calibration", {})
    if isinstance(calibration, Mapping) and calibration.get("status") == "computed" and calibration.get("ece") is not None:
        return f"The results artifact reports a forecast calibration check with ECE={float(calibration['ece']):.4f}. Forecast probabilities remain the stored model outputs; no calibration transform is recorded."
    return "The results artifact does not report a computed forecast calibration check. Forecast bars show stored model probabilities and should be treated as uncertain."


EVIDENCE_BUILDERS = Registry()
EVIDENCE_BUILDERS.register("behavioral", BehavioralEvidenceBuilder)

__all__ = ["BehavioralEvidenceBuilder", "EVIDENCE_BUILDERS"]
