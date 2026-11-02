import pytest

from unilab.tasks.locomotion.wheelbipe_v14.route_demo_video import compact_frame_indices


@pytest.mark.parametrize("hold_seconds", [0, 1, 2, 3])
def test_short_final_hold_keeps_every_frame(hold_seconds):
    flags = [False] * 15 + [True] * (hold_seconds * 10)
    assert compact_frame_indices(flags, fps=10, completed=True) == list(range(len(flags)))


@pytest.mark.parametrize("fps", [1, 10, 30])
def test_long_successful_hold_keeps_arrival_and_final_stop(fps):
    route_frames = 7 * fps
    flags = [False] * route_frames + [True] * (60 * fps)
    kept = compact_frame_indices(flags, fps=fps, completed=True)
    assert kept == list(range(route_frames + fps)) + list(range(65 * fps, 67 * fps))
    assert len(kept) == route_frames + 3 * fps
    assert kept[-1] == len(flags) - 1


def test_failed_run_keeps_full_near_goal_wait():
    flags = [False] * 20 + [True] * 600
    assert compact_frame_indices(flags, fps=10, completed=False) == list(range(len(flags)))


def test_leaving_goal_preserves_earlier_hold():
    flags = [False] * 20 + [True] * 600 + [False] * 10
    assert compact_frame_indices(flags, fps=10, completed=True) == list(range(len(flags)))


def test_only_final_visit_is_shortened_when_robot_returns_to_goal():
    earlier_route_and_hold = [False] * 20 + [True] * 100 + [False] * 20
    flags = earlier_route_and_hold + [True] * 100
    kept = compact_frame_indices(flags, fps=10, completed=True)
    assert kept[:140] == list(range(140))
    assert kept[140:] == list(range(140, 150)) + list(range(220, 240))


def test_empty_video_has_no_selected_frames():
    assert compact_frame_indices([], fps=10, completed=True) == []


@pytest.mark.parametrize("fps", [0, -1])
@pytest.mark.parametrize("completed", [False, True])
def test_nonpositive_frame_rate_is_rejected(fps, completed):
    with pytest.raises(ValueError, match="positive"):
        compact_frame_indices([], fps=fps, completed=completed)
