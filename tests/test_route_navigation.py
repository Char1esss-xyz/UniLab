import math

import pytest

from unilab.tasks.locomotion.wheelbipe_v14.route_navigation import (
    FollowerConfig,
    RouteFollower,
    distance_to_route,
    make_courses,
    marker_clearance,
)


def test_reference_dimensions_and_marker_clearance():
    corner, straight, turn = make_courses()
    assert corner.points == ((0, 0), (0, 5), (5, 5))
    assert corner.length == pytest.approx(10)
    assert straight.length == pytest.approx(5)
    assert turn.start == (0, 0)
    assert turn.goal == (2, 0)
    assert turn.marker_center == (1, 5)
    assert max(point[1] for point in turn.points) == pytest.approx(6)
    assert turn.length == pytest.approx(10 + math.pi, abs=0.01)
    for course in (corner, turn):
        assert course.marker_center is not None
        # The whole polyline, including arc chords, clears the projected body.
        assert distance_to_route(course, course.marker_center) > 0.45 + course.marker_radius
    assert marker_clearance(straight, straight.start) == math.inf
    assert marker_clearance(corner, corner.marker_center) == pytest.approx(-0.6)


def test_ordered_waypoints_prevent_shortcut_to_goal():
    course = make_courses()[2]
    follower = RouteFollower(course, FollowerConfig(settle_steps=2))
    for _ in range(5):
        command = follower.update(course.goal, 0, 0, 0)
        assert not command.complete
        assert command.waypoint_index == 1
    for point in course.points[1:-1]:
        follower.update(point, 0, 0, 0)
    assert follower.waypoint_index == len(course.points) - 1
    assert not follower.update(course.goal, 0, 0, 0).complete
    assert follower.update(course.goal, 0, 0, 0).complete


def test_finish_requires_arrival_and_continuously_measured_stop():
    course = make_courses()[1]
    follower = RouteFollower(course, FollowerConfig(settle_steps=3))
    assert not follower.update(course.goal, 0, 0.3, 0).complete
    assert follower.settled_steps == 0
    assert not follower.update(course.goal, 0, 0, 0).complete
    assert not follower.update(course.goal, 0, 0, 0.2).complete
    assert follower.settled_steps == 0
    follower.update(course.goal, 0, 0, 0)
    follower.update((0, 4.7), 0, 0, 0)
    assert follower.settled_steps == 0
    for _ in range(2):
        command = follower.update(course.goal, 0, 0, 0)
        assert (command.forward_speed, command.yaw_rate) == (0, 0)
        assert not command.complete
    assert follower.update(course.goal, 0, 0, 0).complete


def test_commands_are_body_forward_and_slow_down_for_turn_and_goal():
    course = make_courses()[1]
    config = FollowerConfig()
    facing_north = RouteFollower(course, config).update((0, 0), math.pi / 2, 0, 0)
    facing_east = RouteFollower(course, config).update((0, 0), 0, 0, 0)
    near_goal = RouteFollower(course, config).update((0, 4.6), math.pi / 2, 0, 0)
    assert facing_north.forward_speed == config.max_speed
    assert facing_north.yaw_rate == 0
    assert facing_east.forward_speed == pytest.approx(0, abs=1e-12)
    assert facing_east.yaw_rate == config.max_yaw_rate
    assert 0 < near_goal.forward_speed < facing_north.forward_speed


@pytest.mark.parametrize("course", make_courses(), ids=lambda course: str(course.scene_id))
def test_kinematic_follower_completes_route_without_crossing_marker(course):
    """Guidance geometry check only; learned-policy validation runs in MuJoCo."""
    follower = RouteFollower(course)
    x, y = course.start
    yaw = course.start_yaw
    speed, turn = 0.0, 0.0
    clearance = math.inf
    largest_deviation = 0.0
    for _ in range(12000):
        command = follower.update((x, y), yaw, speed, turn)
        clearance = min(clearance, marker_clearance(course, (x, y)))
        largest_deviation = max(largest_deviation, distance_to_route(course, (x, y)))
        if command.complete:
            break
        speed, turn = command.forward_speed, command.yaw_rate
        x += speed * math.cos(yaw) * 0.02
        y += speed * math.sin(yaw) * 0.02
        yaw += turn * 0.02
    assert follower.complete
    assert math.dist((x, y), course.goal) <= follower.config.goal_tolerance
    assert largest_deviation < 0.25
    assert clearance > 0


def test_nonfinite_observation_fails_before_generating_commands():
    follower = RouteFollower(make_courses()[0])
    with pytest.raises(ValueError, match="finite"):
        follower.update((float("nan"), 0), 0, 0, 0)
