"""Deterministic CERT r4.2-shaped data simulation for pipeline testing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "simulated"
CERT_FILES = {
    "logon": ["id", "date", "user", "pc", "activity"],
    "device": ["id", "date", "user", "pc", "activity"],
    "file": ["id", "date", "user", "pc", "filename", "content"],
    "http": ["id", "date", "user", "pc", "url", "content"],
    "email": ["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachment_count", "content"],
}
LABEL_COLUMNS = ["entity_id", "start", "end", "scenario", "stealth", "stealth_level", "attack_params", "dataset"]


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters controlling one reproducible simulation run."""

    seed: int = 17
    users: int = 30
    days: int = 30
    attacks: bool = True
    start_date: str = "2025-01-01"
    include_suspicious_account: bool = False

    def validate(self) -> None:
        """Validate simulation dimensions and schema options."""
        if self.users < 3:
            raise ValueError("users must be at least 3 so all stealth levels can be assigned")
        if self.days < 1:
            raise ValueError("days must be positive")
        if self.include_suspicious_account:
            raise ValueError("suspicious_account is optional but unsupported by CERT logon.csv, which only has Logon/Logoff")


def simulate_cert(
    output_dir: str | Path = "data/raw/simulated",
    *,
    seed: int = 17,
    users: int = 30,
    days: int = 30,
    attacks: bool = True,
    start_date: str = "2025-01-01",
    include_suspicious_account: bool = False,
) -> Path:
    """Write deterministic CERT-shaped CSVs, labels, users, and metadata."""
    config = SimulationConfig(seed, users, days, attacks, start_date, include_suspicious_account)
    config.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    start = _parse_start(config.start_date)
    user_frame = _make_users(config.users)
    attack_plan = _attack_plan(user_frame, start, config.days) if config.attacks else []
    event_rows = _make_benign_events(user_frame, start, config.days, attack_plan, rng)
    if config.attacks:
        _inject_attacks(event_rows, attack_plan, start, config.days)
    frames = {name: _frame(rows, columns) for name, columns, rows in _group_rows(event_rows).values()}
    for name, frame in frames.items():
        frame.to_csv(output / f"{name}.csv", index=False, date_format="%m/%d/%Y %H:%M:%S")
    user_frame.to_csv(output / "users.csv", index=False)
    labels = _labels(attack_plan)
    labels.to_csv(output / "labels.csv", index=False, date_format="%m/%d/%Y %H:%M:%S")
    metadata = {
        "dataset": DATASET,
        "seed": config.seed,
        "users": config.users,
        "days": config.days,
        "attacks": config.attacks,
        "optional_scenarios": {
            "suspicious_account": {
                "included": False,
                "reason": "CERT logon.csv supports Logon/Logoff only; failed-logon activity is not representable",
            }
        },
        "files": {name: {"dataset": DATASET, "columns": columns} for name, columns in CERT_FILES.items()},
    }
    (output / "simulation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output


def _parse_start(value: str) -> datetime:
    parsed = datetime.strptime(value, "%Y-%m-%d")
    return parsed.replace(tzinfo=timezone.utc)


def _make_users(count: int) -> pd.DataFrame:
    roles = ["analyst", "engineer", "it_admin", "finance", "hr", "sales", "researcher", "night_shift", "traveller"]
    rows = []
    for index in range(count):
        role = roles[index % len(roles)]
        if role == "night_shift":
            work_start, work_end = 22, 6
        elif role == "it_admin":
            work_start, work_end = 8, 18
        elif role == "sales":
            work_start, work_end = 9, 17
        else:
            work_start, work_end = 9, 17
        rows.append({
            "user": f"user-{index + 1:04d}",
            "role": role,
            "pc": f"PC-{index % max(3, count // 5):03d}",
            "work_start": work_start,
            "work_end": work_end,
            "weekend_pattern": "reduced" if role in {"it_admin", "sales"} else "off",
            "travel_pattern": "weekly" if role == "traveller" else "none",
            "peer_group": f"peer-{index % 5:02d}",
            "dataset": DATASET,
        })
    return pd.DataFrame(rows)


def _attack_plan(users: pd.DataFrame, start: datetime, days: int) -> list[dict[str, object]]:
    selected = users.tail(3).reset_index(drop=True)
    specs = [
        ("fast_loud", "fast_loud", 1, max(2, min(days - 1, 3))),
        ("slow_weeks", "slow_weeks", max(1, days // 4), max(2, days - 4)),
        ("inside_hours", "inside_hours", max(1, days // 3), max(2, days - 2)),
    ]
    plan = []
    for row, (scenario, level, start_offset, end_offset) in zip(selected.to_dict("records"), specs, strict=True):
        attack_start = start + timedelta(days=start_offset)
        attack_end = start + timedelta(days=end_offset, hours=18)
        plan.append({
            "entity_id": row["user"],
            "pc": row["pc"],
            "scenario": scenario,
            "stealth_level": level,
            "start": attack_start,
            "end": attack_end,
            "params": {
                "stealth_level": level,
                "behaviours": ["after_hours_logons", "rising_removable_device_use", "file_copies", "rare_domains", "departure"],
                "departure": attack_end.isoformat(),
            },
        })
    return plan


def _make_benign_events(users: pd.DataFrame, start: datetime, days: int, plan: list[dict[str, object]], rng: np.random.Generator) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    departures = {item["entity_id"]: item["end"] for item in plan}
    for day_index in range(days):
        day = start + timedelta(days=day_index)
        weekend = day.weekday() >= 5
        holiday = day.month == 1 and day.day == 1
        for user in users.to_dict("records"):
            if user["user"] in departures and day > departures[user["user"]].replace(hour=0, minute=0, second=0, microsecond=0):
                continue
            active = not holiday and (not weekend or user["weekend_pattern"] == "reduced")
            if not active:
                continue
            start_hour = int(user["work_start"])
            if user["role"] == "it_admin":
                start_hour = 7
            event_user = dict(user)
            if user["role"] == "traveller" and day_index % 4 == 0:
                event_user["pc"] = f"PC-travel-{day_index % 3:02d}"
            timestamp = day + timedelta(hours=start_hour, minutes=5)
            _append(rows, "logon", event_user, timestamp, activity="Logon")
            if user["role"] == "it_admin":
                for hour in range(8, 17, 2):
                    _append(rows, "device", event_user, day + timedelta(hours=hour, minutes=10), activity="connect")
                    _append(rows, "device", event_user, day + timedelta(hours=hour, minutes=40), activity="disconnect")
            if user["role"] in {"engineer", "researcher"} or day_index % 5 == 0:
                _append(rows, "http", event_user, day + timedelta(hours=start_hour + 2), url="https://intranet.example.test/wiki", content="")
            deadline_week = day_index % 10 in {7, 8, 9}
            if deadline_week:
                _append(rows, "http", event_user, day + timedelta(hours=start_hour + 1), url="https://intranet.example.test/deadline", content="")
            if rng.random() < (0.35 if user["role"] == "sales" else 0.12) or deadline_week:
                _append(rows, "email", event_user, day + timedelta(hours=start_hour + 3), size=2400 if deadline_week else 1200, attachment_count=2 if deadline_week else 0)
            _append(rows, "logon", event_user, day + timedelta(hours=int(user["work_end"])), activity="Logoff")
    return rows


def _inject_attacks(rows: list[dict[str, object]], plan: list[dict[str, object]], start: datetime, days: int) -> None:
    for item in plan:
        user = {"user": item["entity_id"], "pc": item["pc"], "role": "insider", "work_start": 9, "work_end": 17}
        attack_start = item["start"]
        attack_end = item["end"]
        current = attack_start
        step = 1 if item["scenario"] == "fast_loud" else (2 if item["scenario"] == "slow_weeks" else 3)
        count = 0
        while current <= attack_end:
            if item["scenario"] == "inside_hours":
                event_time = current.replace(hour=10, minute=15)
            elif item["scenario"] == "slow_weeks":
                event_time = current.replace(hour=18, minute=35)
            else:
                event_time = current.replace(hour=1, minute=20)
            _append(rows, "logon", user, event_time, activity="Logon")
            _append(rows, "device", user, event_time + timedelta(minutes=5), activity="connect")
            copies = 1 + count // 3
            for copy_index in range(copies):
                _append(rows, "file", user, event_time + timedelta(minutes=10 + copy_index), filename=f"project_{count}_{copy_index}.pdf", content="")
            _append(rows, "http", user, event_time + timedelta(minutes=20), url=f"https://rare-{item['scenario']}-{count}.example.test/export", content="")
            count += 1
            current += timedelta(days=step)


def _append(rows: list[dict[str, object]], kind: str, user: dict[str, object], timestamp: datetime, **values: object) -> None:
    row = {"date": timestamp.astimezone(timezone.utc).strftime("%m/%d/%Y %H:%M:%S"), "user": user["user"], "pc": user["pc"]}
    row.update(values)
    rows.append({"kind": kind, **row})


def _group_rows(rows: list[dict[str, object]]) -> dict[str, tuple[str, list[str], list[dict[str, object]]]]:
    grouped = {}
    for kind, columns in CERT_FILES.items():
        selected = [row for row in rows if row["kind"] == kind]
        for index, row in enumerate(selected, start=1):
            row["id"] = index
            if kind == "email":
                row.setdefault("to", "team@example.test")
                row.setdefault("cc", "")
                row.setdefault("bcc", "")
                row.setdefault("from", f"{row['user']}@example.test")
                row.setdefault("size", 1200)
                row.setdefault("attachment_count", 0)
                row.setdefault("content", "")
            elif kind == "file":
                row.setdefault("filename", "report.txt")
                row.setdefault("content", "")
            elif kind == "http":
                row.setdefault("url", "https://intranet.example.test/")
                row.setdefault("content", "")
            grouped[kind] = (kind, columns, selected)
    return grouped


def _frame(rows: list[dict[str, object]], columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{column: row.get(column, "") for column in columns} for row in rows], columns=columns)


def _labels(plan: list[dict[str, object]]) -> pd.DataFrame:
    rows = [{
        "entity_id": item["entity_id"],
        "start": item["start"].strftime("%m/%d/%Y %H:%M:%S"),
        "end": item["end"].strftime("%m/%d/%Y %H:%M:%S"),
        "scenario": item["scenario"],
        "stealth": True,
        "stealth_level": item["stealth_level"],
        "attack_params": json.dumps(item["params"], sort_keys=True),
        "dataset": DATASET,
    } for item in plan]
    return pd.DataFrame(rows, columns=LABEL_COLUMNS)


if __name__ == "__main__":
    print(f"Wrote simulated CERT CSVs to {simulate_cert()}")

