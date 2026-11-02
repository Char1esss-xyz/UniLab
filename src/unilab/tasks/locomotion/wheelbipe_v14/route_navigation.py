"""Planar courses and velocity guidance for the Wheelbipe route demo.

Coordinates are metres, yaw zero points along +X, and +Y is north. The reference
image does not specify marker size or a turn radius, so those are explicit demo
choices: a 0.15 m marker, a sharp 5 m by 5 m L, and a 1 m radius U-turn beyond
the marker at (1, 5). This module only generates body-forward/yaw commands; the
trained policy and simulation remain responsible for moving the robot.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Point = tuple[float, float]


@dataclass(frozen=True)
class CourseSpec:
    scene_id: int
    name: str
    points: tuple[Point, ...]
    start_yaw: float = math.pi / 2
    marker_center: Point | None = None
    marker_radius: float = 0.15

    @property
    def start(self) -> Point:
        return self.points[0]

    @property
    def goal(self) -> Point:
        return self.points[-1]

    @property
    def length(self) -> float:
        return sum(math.dist(a, b) for a, b in zip(self.points, self.points[1:]))


def make_courses(marker_radius: float = 0.15) -> tuple[CourseSpec, ...]:
    """Return the three ordered reference routes, with separate reset positions."""
    if not math.isfinite(marker_radius) or marker_radius <= 0:
        raise ValueError("marker_radius must be finite and positive")
    arc = tuple(
        (1 + math.cos(math.pi - i * math.pi / 12), 5 + math.sin(math.pi - i * math.pi / 12))
        for i in range(1, 13)
    )
    return (
        CourseSpec(
            1,
            "L turn",
            ((0.0, 0.0), (0.0, 5.0), (5.0, 5.0)),
            marker_center=(0.75, 4.25),
            marker_radius=marker_radius,
        ),
        CourseSpec(2, "Straight", ((0.0, 0.0), (0.0, 5.0)), marker_radius=marker_radius),
        CourseSpec(
            3,
            "U turn",
            ((0.0, 0.0), (0.0, 5.0), *arc, (2.0, 0.0)),
            marker_center=(1.0, 5.0),
            marker_radius=marker_radius,
        ),
    )


def _segment_distance(position: Sequence[float], start: Point, end: Point) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    squared_length = dx * dx + dy * dy
    if squared_length == 0:
        return math.hypot(position[0] - start[0], position[1] - start[1])
    fraction = ((position[0] - start[0]) * dx + (position[1] - start[1]) * dy) / squared_length
    fraction = max(0.0, min(1.0, fraction))
    return math.hypot(
        position[0] - start[0] - fraction * dx, position[1] - start[1] - fraction * dy
    )


def distance_to_route(course: CourseSpec, position: Sequence[float]) -> float:
    """Shortest distance to the reference polyline, independent of route progress."""
    return min(_segment_distance(position, a, b) for a, b in zip(course.points, course.points[1:]))


def marker_clearance(
    course: CourseSpec, position: Sequence[float], chassis_radius: float = 0.45
) -> float:
    """Conservative planar disk clearance; this is not a physics contact query.

    Positive values mean the projected disks are separated. A route without a
    marker returns infinity. The caller may additionally inspect actual contacts.
    """
    if course.marker_center is None:
        return math.inf
    return (
        math.hypot(position[0] - course.marker_center[0], position[1] - course.marker_center[1])
        - course.marker_radius
        - chassis_radius
    )


@dataclass(frozen=True)
class FollowerConfig:
    max_speed: float = 0.6
    max_yaw_rate: float = 0.8
    heading_gain: float = 1.5
    approach_gain: float = 1.0
    waypoint_tolerance: float = 0.18
    goal_tolerance: float = 0.2
    stop_speed: float = 0.08
    stop_yaw_rate: float = 0.1
    settle_steps: int = 50

    def __post_init__(self) -> None:
        values = (
            self.max_speed,
            self.max_yaw_rate,
            self.heading_gain,
            self.approach_gain,
            self.waypoint_tolerance,
            self.goal_tolerance,
            self.stop_speed,
            self.stop_yaw_rate,
        )
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("follower limits and tolerances must be finite and positive")
        if self.settle_steps < 1:
            raise ValueError("settle_steps must be at least one")


@dataclass(frozen=True)
class NavigationCommand:
    forward_speed: float
    yaw_rate: float
    complete: bool
    waypoint_index: int
    distance_to_goal: float
    heading_error: float = 0.0


class RouteFollower:
    """Visit waypoints in order, then require a measured stationary finish.

    Call once per policy step (0.02 s in the demo). Completion therefore requires
    one second of stationary observations with the default ``settle_steps=50``;
    this is a stopping criterion, not a competition timing score.
    """

    def __init__(self, course: CourseSpec, config: FollowerConfig | None = None) -> None:
        if len(course.points) < 2:
            raise ValueError("a course needs at least a start and a goal")
        self.course = course
        self.config = config or FollowerConfig()
        self.waypoint_index = 1
        self.settled_steps = 0
        self.complete = False

    def update(
        self,
        position_xy: Sequence[float],
        yaw: float,
        linear_speed: float,
        yaw_rate: float,
    ) -> NavigationCommand:
        """Return forward m/s and yaw rad/s from measured planar robot state."""
        if any(
            not math.isfinite(value)
            for value in (position_xy[0], position_xy[1], yaw, linear_speed, yaw_rate)
        ):
            raise ValueError("navigation state must be finite")
        position = (position_xy[0], position_xy[1])
        goal_distance = math.dist(position, self.course.goal)
        last_index = len(self.course.points) - 1
        while (
            self.waypoint_index < last_index
            and math.dist(position, self.course.points[self.waypoint_index])
            <= self.config.waypoint_tolerance
        ):
            self.waypoint_index += 1

        at_goal = self.waypoint_index == last_index and goal_distance <= self.config.goal_tolerance
        if at_goal:
            stopped = (
                abs(linear_speed) <= self.config.stop_speed
                and abs(yaw_rate) <= self.config.stop_yaw_rate
            )
            self.settled_steps = self.settled_steps + 1 if stopped else 0
            self.complete = self.complete or self.settled_steps >= self.config.settle_steps
        else:
            self.settled_steps = 0

        if at_goal or self.complete:
            return NavigationCommand(0.0, 0.0, self.complete, self.waypoint_index, goal_distance)

        target = self.course.points[self.waypoint_index]
        heading = math.atan2(target[1] - position[1], target[0] - position[0])
        error = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
        turn = max(
            -self.config.max_yaw_rate,
            min(self.config.max_yaw_rate, self.config.heading_gain * error),
        )
        distance = math.dist(position, target)
        speed = min(self.config.max_speed, self.config.approach_gain * distance)
        # A wheel robot has no lateral command: turn first when the target is
        # beside/behind it, and reduce corner cutting as the yaw error grows.
        speed *= max(0.0, math.cos(error)) ** 2
        return NavigationCommand(speed, turn, False, self.waypoint_index, goal_distance, error)
