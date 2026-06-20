"""Local data access helper for the Flask webapp."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from src.paths import DATA_DIR, DATABASE_DIR

EVENTS_CSV_PATH = DATA_DIR / "attendance_events.csv"
EMBEDDINGS_JSON_PATH = DATABASE_DIR / "embeddings.json"


def read_events(limit: int = 50, decision: str = "all") -> list[dict]:
    """Read attendance events from CSV, returning newest first."""
    if not EVENTS_CSV_PATH.exists():
        return []

    events = []
    try:
        with EVENTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Filter by decision if requested
                if decision != "all" and row.get("decision") != decision:
                    continue
                events.append(dict(row))
    except Exception:
        return []

    # Reverse to get newest first
    events.reverse()
    return events[:limit]


def event_summary() -> dict[str, int]:
    """Return counts of each decision type from the CSV."""
    summary = {
        "recognized": 0,
        "unknown": 0,
        "too_small": 0,
        "pose_rejected": 0,
    }
    if not EVENTS_CSV_PATH.exists():
        return summary

    try:
        with EVENTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dec = row.get("decision", "unknown")
                if dec in summary:
                    summary[dec] += 1
                else:
                    summary["unknown"] += 1
    except Exception:
        pass
    return summary


def list_persons() -> list[dict]:
    """List registered persons and their sample count from the database metadata."""
    if not EMBEDDINGS_JSON_PATH.exists():
        return []

    try:
        meta_data = json.loads(EMBEDDINGS_JSON_PATH.read_text(encoding="utf-8"))
        person_ids = meta_data.get("person_ids", [])
        
        counts = {}
        for pid in person_ids:
            counts[pid] = counts.get(pid, 0) + 1
            
        persons = []
        for pid, count in counts.items():
            persons.append({
                "person_id": pid,
                "num_samples": count,
            })
        return persons
    except Exception:
        return []


def distance_hist() -> dict[str, list[float]]:
    """Return raw distance scores grouped by decision for histogram visualization."""
    result = {"recognized": [], "unknown": []}
    if not EVENTS_CSV_PATH.exists():
        return result

    try:
        with EVENTS_CSV_PATH.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                dec = row.get("decision")
                dist_str = row.get("distance")
                if dec in result and dist_str:
                    try:
                        result[dec].append(float(dist_str))
                    except ValueError:
                        pass
    except Exception:
        pass
    return result
