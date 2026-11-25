"""Press/release pairing and quality auditing for Clarkson II.

The pairing policy is deliberately independent of model performance.  It emits
stable pair identifiers so split leakage can be checked after windowing.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Iterable

MAX_HOLD_SECONDS = 5.0
MAX_FLIGHT_SECONDS = 60.0
IDLE_GAP_SECONDS = 30.0


@dataclass
class PairingResult:
    rows: list[dict]
    stats: dict


def pair_events(events: Iterable[dict], user_id: str, policy: str = "fifo") -> PairingResult:
    """Pair key-down/key-up events and calculate timing features.

    ``fifo`` matches the oldest outstanding press for a key, ``lifo`` matches
    the newest, and ``nonoverlap`` rejects a press when that key already has an
    outstanding press.  All policies retain the same timestamp-reset repair.
    """
    if policy not in {"fifo", "lifo", "nonoverlap"}:
        raise ValueError(f"Unknown pairing policy: {policy}")
    stats = Counter()
    active = defaultdict(deque)
    rows = []
    previous_event = previous_press = previous_release = None
    first_timestamp = None
    segment_id = burst_id = pair_index = 0
    last_valid_pair_timestamp = None

    for row in events:
        stats["input_events"] += 1
        try:
            timestamp = int(row["timestamp_100ns"])
            flag = str(row["flag"])
            key = str(row["key"])
        except (KeyError, TypeError, ValueError):
            stats["invalid_input_events"] += 1
            continue
        if first_timestamp is None:
            first_timestamp = timestamp
        if previous_event is not None and timestamp < previous_event:
            stats["timestamp_backsteps"] += 1
            stats["discarded_presses_at_backstep"] += sum(map(len, active.values()))
            active.clear()
            segment_id += 1
            burst_id += 1
            previous_press = previous_release = last_valid_pair_timestamp = None
        event_interval = (timestamp - previous_event) / 1e7 if previous_event is not None else None
        if flag == "0":
            stats["press_events"] += 1
            press_to_press = (timestamp - previous_press) / 1e7 if previous_press is not None else None
            release_to_press = (timestamp - previous_release) / 1e7 if previous_release is not None else None
            if policy == "nonoverlap" and active[key]:
                stats["overlapping_presses_rejected"] += 1
            else:
                active[key].append((timestamp, press_to_press, release_to_press, event_interval))
            previous_press = timestamp
        elif flag == "1":
            stats["release_events"] += 1
            if not active[key]:
                stats["unmatched_releases"] += 1
            else:
                press_timestamp, press_to_press, release_to_press, event_interval = (
                    active[key].popleft() if policy == "fifo" else active[key].pop()
                )
                hold_seconds = (timestamp - press_timestamp) / 1e7
                if hold_seconds < 0:
                    stats["negative_holds"] += 1
                elif hold_seconds > MAX_HOLD_SECONDS:
                    stats["long_holds"] += 1
                elif release_to_press is not None and release_to_press > MAX_FLIGHT_SECONDS:
                    stats["long_flights"] += 1
                else:
                    if last_valid_pair_timestamp is not None and timestamp - last_valid_pair_timestamp > IDLE_GAP_SECONDS * 1e7:
                        burst_id += 1
                    pair_index += 1
                    rows.append({
                        "user_id": user_id, "segment_id": segment_id, "burst_id": burst_id,
                        "pair_index": pair_index, "press_timestamp_100ns": press_timestamp,
                        "release_timestamp_100ns": timestamp,
                        "press_elapsed_seconds": (press_timestamp - first_timestamp) / 1e7,
                        "release_elapsed_seconds": (timestamp - first_timestamp) / 1e7,
                        "key": key, "hold_seconds": hold_seconds,
                        "press_to_press_seconds": press_to_press,
                        "release_to_press_seconds": release_to_press,
                        "inter_event_seconds": event_interval,
                        "pair_id": f"{user_id}:{segment_id}:{burst_id}:{pair_index}",
                    })
                    stats["valid_pairs"] += 1
                    last_valid_pair_timestamp = timestamp
                # This update is essential: release-to-press is measured from
                # the previous release, not from the previous press.
                previous_release = timestamp
        else:
            stats["invalid_flags"] += 1
        previous_event = timestamp
    stats["unmatched_presses"] = sum(map(len, active.values()))
    stats["segments"] = segment_id + 1
    stats["bursts_before_filter"] = burst_id + 1
    stats["user_id"] = user_id
    stats["pairing_policy"] = policy
    return PairingResult(rows, dict(stats))


def audit_policies(event_rows: list[dict], user_id: str) -> list[dict]:
    """Return comparable quality metrics for all supported policies."""
    out = []
    for policy in ("fifo", "lifo", "nonoverlap"):
        result = pair_events(event_rows, user_id, policy)
        values = [r["release_to_press_seconds"] for r in result.rows if r["release_to_press_seconds"] is not None]
        out.append({
            "user_id": user_id, "pairing_policy": policy,
            "valid_pairs": len(result.rows), "release_to_press_nonnull": len(values),
            "release_to_press_median": sorted(values)[len(values)//2] if values else None,
            **{k: result.stats.get(k, 0) for k in (
                "unmatched_releases", "unmatched_presses", "negative_holds",
                "long_holds", "long_flights", "timestamp_backsteps",
                "overlapping_presses_rejected")},
        })
    return out
