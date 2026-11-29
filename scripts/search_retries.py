"""Explicit reservations for failed clocked trials. Never retry without evidence."""
import json
from pathlib import Path


def reservations():
    directory = Path(__file__).resolve().parents[1] / "backtests"
    records = [json.loads((directory / f"scale-{key}-fresh-retry.json").read_text()) for key in ("lmr", "rfp")]
    return {record["candidate"]: record for record in records}
