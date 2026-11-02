"""Follow-camera video with command readout and a small course overview."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from unilab.tasks.locomotion.wheelbipe_v14.route_demo_video import compact_frame_indices
from unilab.tasks.locomotion.wheelbipe_v14.route_navigation import CourseSpec

mujoco = importlib.import_module("mujoco")


@dataclass
class _VideoFrame:
    step: int
    snapshot: np.ndarray
    position: np.ndarray
    yaw: float
    forward_command: float
    yaw_command: float
    trace_count: int
    near_goal: bool


class DemoVideo:
    """Capture small physics snapshots, then render the selected real frames.

    Physics and the full stopping check run before video editing. Only a
    successful final continuous wait in the goal area can be abbreviated.
    """

    def __init__(self, env: Any, course: CourseSpec, path: Path, fps: int) -> None:
        self.path = path
        self.course = course
        self.fps = fps
        self.frames: list[_VideoFrame] = []
        self.positions: list[list[float]] = []
        self.exported_frames = 0
        self.model = env.get_playback_model(0)
        self.data = mujoco.MjData(self.model)
        self.layout = env.get_physics_state_layout()
        self.follow_renderer = mujoco.Renderer(self.model, width=1280, height=720)
        self.overview_renderer = mujoco.Renderer(self.model, width=352, height=264)
        self.writer = imageio.get_writer(
            str(path),
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=1,
            ffmpeg_log_level="error",
        )
        self.font = ImageFont.truetype("DejaVuSans.ttf", 25)
        self.overview = mujoco.MjvCamera()
        points = np.asarray(course.points)
        self.overview.lookat[:] = [*list((points.min(0) + points.max(0)) / 2), 0.0]
        self.overview.distance = 9.3
        self.overview.elevation = -90
        self.overview.azimuth = 90
        self.follow = mujoco.MjvCamera()
        self.follow.distance = 1.6
        self.follow.elevation = -22
        self.follow_heading: float | None = None

    def append(self, env: Any) -> None:
        from unilab.tasks.locomotion.wheelbipe_v14.route_demo import measured_state

        route = env.route_demo
        position, yaw, _, _ = measured_state(env)
        command = env.action_manager.get_term("motors").command[0]
        final_waypoint = route.follower.waypoint_index == len(self.course.points) - 1
        frame = _VideoFrame(
            route.steps,
            np.asarray(env.get_physics_state_snapshot())[0].copy(),
            position.copy(),
            yaw,
            float(command[0]),
            float(command[2]),
            len(route.positions),
            final_waypoint
            and math.dist(position[:2], self.course.goal) <= route.follower.config.goal_tolerance,
        )
        self.positions = route.positions
        if self.frames and self.frames[-1].step == frame.step:
            self.frames[-1] = frame
        else:
            self.frames.append(frame)

    def _render(self, capture: _VideoFrame) -> None:
        parts = self.layout.split_state(capture.snapshot)
        self.data.qpos[:] = parts.qpos
        self.data.qvel[:] = parts.qvel
        mujoco.mj_forward(self.model, self.data)
        if self.follow_heading is None:
            self.follow_heading = capture.yaw
        else:
            difference = math.atan2(
                math.sin(capture.yaw - self.follow_heading),
                math.cos(capture.yaw - self.follow_heading),
            )
            self.follow_heading += 0.35 * difference
        # MuJoCo azimuth zero views from -X toward +X: match the robot's yaw
        # for a rear camera, plus a fixed rear-quarter offset.
        self.follow.azimuth = math.degrees(self.follow_heading) + 25
        self.follow.lookat[:] = capture.position + np.array([0, 0, 0.04])
        self.follow_renderer.update_scene(self.data, camera=self.follow)
        frame = Image.fromarray(self.follow_renderer.render())

        self.overview_renderer.update_scene(self.data, camera=self.overview)
        positions = self.positions[: capture.trace_count]
        for position in positions[:: max(1, len(positions) // 350)]:
            scene = self.overview_renderer.scene
            if scene.ngeom >= scene.maxgeom:
                break
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([0.025, 0.025, 0.025]),
                pos=np.array([*position, 0.03]),
                mat=np.eye(3).reshape(-1),
                rgba=np.array([0.95, 0.15, 0.15, 1.0]),
            )
            scene.ngeom += 1
        overview = Image.fromarray(self.overview_renderer.render())
        frame.paste(overview, (912, 16))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((910, 14, 1265, 281), outline="white", width=2)
        for i, text in enumerate(
            (
                f"v_cmd: {capture.forward_command:+.2f} m/s",
                f"yaw_cmd: {capture.yaw_command:+.2f} rad/s",
            )
        ):
            draw.text(
                (20, 18 + i * 36),
                text,
                font=self.font,
                fill="white",
                stroke_width=2,
                stroke_fill="#172233",
            )
        self.writer.append_data(np.asarray(frame))

    def finish(self, result: str) -> None:
        indices = compact_frame_indices(
            [frame.near_goal for frame in self.frames], self.fps, result == "completed"
        )
        for index in indices:
            self._render(self.frames[index])
        self.exported_frames = len(indices)

    def close(self) -> None:
        self.writer.close()
        self.follow_renderer.close()
        self.overview_renderer.close()
