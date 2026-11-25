import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clarkson2_preprocessing"))
from pairing import pair_events


def rows(events):
    return [{"timestamp_100ns": str(t), "flag": str(f), "key": k} for t, f, k in events]


def test_release_to_press_uses_previous_release():
    result = pair_events(rows([(0, 0, "A"), (10, 1, "A"), (20, 0, "B"), (30, 1, "B")]), "u")
    assert result.rows[1]["release_to_press_seconds"] == 1e-6


def test_fifo_and_lifo_are_explicit_for_repeated_key():
    events = rows([(0, 0, "A"), (1, 0, "A"), (2, 1, "A"), (3, 1, "A")])
    fifo = pair_events(events, "u", "fifo").rows
    lifo = pair_events(events, "u", "lifo").rows
    assert fifo[0]["hold_seconds"] > lifo[0]["hold_seconds"]


def test_timestamp_backstep_clears_active_presses():
    result = pair_events(rows([(100, 0, "A"), (90, 1, "A"), (110, 0, "B"), (120, 1, "B")]), "u")
    assert result.stats["timestamp_backsteps"] == 1
    assert result.stats["unmatched_releases"] == 1


def test_nonoverlap_rejects_second_outstanding_press():
    result = pair_events(rows([(0, 0, "A"), (1, 0, "A"), (2, 1, "A")]), "u", "nonoverlap")
    assert result.stats["overlapping_presses_rejected"] == 1
    assert len(result.rows) == 1
