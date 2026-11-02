"""Frame selection for compact route-demo videos."""

from __future__ import annotations

from collections.abc import Sequence


def compact_frame_indices(near_goal: Sequence[bool], fps: int, completed: bool) -> list[int]:
    """Keep the route and three seconds of a successful final near-goal hold.

    Only a contiguous near-goal suffix of a completed run is shortened. Its
    first second shows arrival and its last two seconds show the final stop.
    Earlier goal visits, failed runs, and holds of at most three seconds remain
    intact. The caller retains the full simulation record separately.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    frame_count = len(near_goal)
    if not completed:
        return list(range(frame_count))

    suffix_start = frame_count
    while suffix_start > 0 and near_goal[suffix_start - 1]:
        suffix_start -= 1
    if frame_count - suffix_start <= 3 * fps:
        return list(range(frame_count))

    return list(range(suffix_start + fps)) + list(range(frame_count - 2 * fps, frame_count))
