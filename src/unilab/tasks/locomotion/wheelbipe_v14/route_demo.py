"""Fixed three-course policy demo, driven through Manager-Based task events."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from rsl_rl.runners import OnPolicyRunner

from unilab.base.config_adapter import BackendAdapter, create_env
from unilab.rl.vec_env import RslRlVecEnvAdapter
from unilab.tasks.locomotion.wheelbipe_v14.route_navigation import (
    CourseSpec,
    RouteFollower,
    distance_to_route,
    make_courses,
    marker_clearance,
)
from unilab.training.experiment import patch_rsl_rl_resume_state
from unilab.utils.seed import apply_configured_training_seed
from unilab.utils.sim2sim import policy_load_dim_guard, resolve_sim2sim_config

MAX_STEPS = 6000  # Resource guard only; no elapsed-time score or episode timeout.
WARMUP_STEPS = 100
FRAME_STRIDE = 5


@dataclass
class RouteState:
    course: CourseSpec
    follower: RouteFollower
    steps: int = 0
    contact_detected: bool = False
    min_marker_clearance: float = math.inf
    max_route_error: float = 0.0
    positions: list[list[float]] = field(default_factory=list)
    parking_heading: float | None = None
    forward_trim: float = 0.0
    yaw_trim: float = 0.0


def _command(env: Any, forward: float, yaw_rate: float) -> None:
    motor = env.action_manager.get_term("motors")
    motor.command[:] = motor.command.new_tensor([forward, 0.0, yaw_rate])
    motor.height_command[:] = 0.30
    motor.heading_env[:] = False
    motor.standing_env[:] = False
    motor.special[:] = 0
    motor.ground_start[:] = False
    motor.zero_torque_until[:] = 0
    motor.command_remaining[:] = 1.0e9
    motor.age[:] = max(2.0, float(motor.age[0]))
    motor.observation_cache = None


def reset_route_robot(env: Any, env_ids: Any, scene_id: int) -> None:
    """Reset to a known start inside the existing manager reset transaction."""
    if env.num_envs != 1:
        raise ValueError("The route demo runs exactly one robot")
    course = make_courses()[scene_id - 1]
    motor = env.action_manager.get_term("motors")
    motor.reset_simulation(env_ids)
    pose = motor.home[:7].reshape(1, 7).clone()
    pose[0, :2] = pose.new_tensor(course.start)
    pose[0, 3:7] = pose.new_tensor(
        [math.cos(course.start_yaw / 2), 0.0, 0.0, math.sin(course.start_yaw / 2)]
    )
    entity = env.scene["robot"]
    entity.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    entity.write_root_link_velocity_to_sim(torch.zeros((1, 6), dtype=pose.dtype), env_ids=env_ids)
    entity.write_joint_state_to_sim(
        motor.home[7:].reshape(1, -1),
        torch.zeros_like(motor.home_velocity[6:]).reshape(1, -1),
        env_ids=env_ids,
    )
    env.route_demo = RouteState(course, RouteFollower(course))
    _command(env, 0.0, 0.0)


def measured_state(env: Any) -> tuple[np.ndarray, float, float, float]:
    position = np.asarray(env.backend.get_base_pos())[0]
    quaternion = np.asarray(env.backend.get_base_quat())[0]
    w, x, y, z = quaternion
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    speed = float(np.linalg.norm(np.asarray(env.backend.get_base_lin_vel())[0, :2]))
    yaw_rate = float(np.asarray(env.backend.get_base_ang_vel())[0, 2])
    return position, yaw, speed, yaw_rate


def advance_route_commands(env: Any, env_ids: Any = None, dt: float | None = None) -> None:
    """Publish external guidance before the next policy observation is built."""
    del env_ids, dt
    route: RouteState = env.route_demo
    position, yaw, speed, yaw_rate = measured_state(env)
    xy = (float(position[0]), float(position[1]))
    route.steps += 1
    route.positions.append([float(position[0]), float(position[1])])
    route.max_route_error = max(route.max_route_error, distance_to_route(route.course, xy))
    route.min_marker_clearance = min(route.min_marker_clearance, marker_clearance(route.course, xy))
    if route.course.marker_center is not None:
        contact = env.backend.get_sensor_data("course_marker_contact")
        route.contact_detected |= bool(np.asarray(contact).any())
    if route.steps <= WARMUP_STEPS or route.contact_detected:
        _command(env, 0.0, 0.0)
        return
    guidance = route.follower.update(xy, yaw, speed, yaw_rate)
    forward, turn = guidance.forward_speed, guidance.yaw_rate
    if (
        guidance.waypoint_index == len(route.course.points) - 1
        and guidance.distance_to_goal <= route.follower.config.goal_tolerance
    ):
        # A zero velocity request alone can leave a learned policy with a small
        # steady drift. Fixed outer-loop damping/trim keeps the actual robot
        # stationary; the completion test still uses measured, unfiltered speed.
        if route.parking_heading is None:
            route.parking_heading = yaw
        velocity = np.asarray(env.backend.get_base_lin_vel())[0]
        body_speed = float(velocity[0] * math.cos(yaw) + velocity[1] * math.sin(yaw))
        goal_error = (route.course.goal[0] - xy[0]) * math.cos(yaw) + (
            route.course.goal[1] - xy[1]
        ) * math.sin(yaw)
        route.forward_trim = float(
            np.clip(route.forward_trim - 0.3 * body_speed * env.cfg.ctrl_dt, -0.15, 0.15)
        )
        route.yaw_trim = float(
            np.clip(route.yaw_trim - 0.3 * yaw_rate * env.cfg.ctrl_dt, -0.3, 0.3)
        )
        heading_error = math.atan2(
            math.sin(route.parking_heading - yaw), math.cos(route.parking_heading - yaw)
        )
        forward = float(np.clip(0.8 * goal_error - body_speed + route.forward_trim, -0.25, 0.25))
        turn = float(np.clip(2 * heading_error - 0.6 * yaw_rate + route.yaw_trim, -0.6, 0.6))
    else:
        route.parking_heading = None
    _command(env, forward, turn)


def write_course_fragment(course: CourseSpec, path: Path) -> None:
    """Materialize static visuals, a collidable marker and its contact sensor."""
    root = ET.Element("mujoco")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    ET.SubElement(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.4 0.4 0.4")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(
        assets,
        "texture",
        name="route_grid",
        type="2d",
        builtin="checker",
        rgb1="0.77 0.81 0.85",
        rgb2="0.9 0.93 0.95",
        width="256",
        height="256",
    )
    ET.SubElement(
        assets,
        "material",
        name="route_ground",
        texture="route_grid",
        texrepeat="20 20",
        texuniform="true",
        reflectance="0",
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "light",
        name="route_light",
        pos="2 3 8",
        dir="0 0 -1",
        directional="true",
        diffuse="0.6 0.6 0.6",
    )
    ET.SubElement(
        world,
        "geom",
        name="route_visual_floor",
        type="plane",
        size="0 0 .01",
        pos="0 0 .001",
        material="route_ground",
        contype="0",
        conaffinity="0",
    )
    for i, (start, end) in enumerate(zip(course.points, course.points[1:])):
        length = math.dist(start, end)
        count = max(1, math.ceil(length / 0.35))
        for j in range(count):
            alpha = (j + 0.5) / count
            center = [start[k] + alpha * (end[k] - start[k]) for k in range(2)]
            angle = math.atan2(end[1] - start[1], end[0] - start[0])
            ET.SubElement(
                world,
                "geom",
                name=f"route_dash_{i}_{j}",
                type="box",
                pos=f"{center[0]} {center[1]} .004",
                size=f"{length / count * 0.32} .025 .002",
                quat=f"{math.cos(angle / 2)} 0 0 {math.sin(angle / 2)}",
                rgba=".15 .22 .30 1",
                contype="0",
                conaffinity="0",
            )
    for name, point, color in (
        ("start", course.start, ".15 .65 .35 .65"),
        ("goal", course.goal, ".15 .45 .95 .65"),
    ):
        ET.SubElement(
            world,
            "geom",
            name=f"route_{name}",
            type="box",
            pos=f"{point[0]} {point[1]} .006",
            size=".45 .45 .003",
            rgba=color,
            contype="0",
            conaffinity="0",
        )
    if course.marker_center is not None:
        x, y = course.marker_center
        ET.SubElement(
            world,
            "geom",
            name="course_marker",
            type="cylinder",
            pos=f"{x} {y} .3",
            size=f"{course.marker_radius} .3",
            rgba="1 .35 .05 1",
            contype="1",
            conaffinity="2",
        )
        sensor = ET.SubElement(root, "sensor")
        ET.SubElement(
            sensor,
            "contact",
            name="course_marker_contact",
            geom1="course_marker",
            data="found",
            num="1",
        )
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")


def course_config(checkpoint: Path, course: CourseSpec, fragment: Path) -> DictConfig:
    """Use the fixed task-owner selection while retaining trained network/I/O."""
    config_root = Path(__file__).resolve().parents[3] / "conf" / "ppo"
    with initialize_config_dir(version_base=None, config_dir=str(config_root)):
        task = compose(config_name="config", overrides=["task=wheelbipe_v14_flat/route_demo"])
    saved = OmegaConf.load(checkpoint.parent / "config.yaml")
    if not isinstance(saved, DictConfig):
        raise TypeError("Checkpoint config must be a mapping")
    # Scene, reset/command events and timeout are demo-owned. The saved actions,
    # observations, reward and networks keep the original policy contract.
    cfg = OmegaConf.merge(
        saved,
        {
            "training": {"sim_backend": task.training.sim_backend, "device": "cpu"},
            "env": {
                "manager_torch_device": "cpu",
                "auto_reset": False,
                "events": task.env.events,
                "terminations": {"time_out": None},
            },
            "algo": {"num_envs": 1},
        },
    )
    if not isinstance(cfg, DictConfig):
        raise TypeError("Demo config must be a mapping")
    cfg.env.events.reset_robot.params.scene_id = course.scene_id
    existing = OmegaConf.select(cfg, "env.scene.fragment_files", default=[])
    cfg.env.scene.fragment_files = [*existing, str(fragment)]
    resolve_sim2sim_config(checkpoint.parent, cfg, strict=True)
    return cfg


def run_course(
    checkpoint: Path, course: CourseSpec, output_dir: Path, *, render: bool = True
) -> dict[str, Any]:
    from unilab.tasks.locomotion.wheelbipe_v14.route_demo_render import DemoVideo

    fragment = output_dir / f"scene_{course.scene_id}.xml"
    write_course_fragment(course, fragment)
    cfg = course_config(checkpoint, course, fragment)
    seed = apply_configured_training_seed(cfg)
    overrides = BackendAdapter(
        cfg, root_dir=Path(__file__).resolve().parents[5]
    ).build_task_env_cfg_override()
    overrides["seed"] = seed.effective_seed
    env = create_env(cfg, num_envs=1, env_cfg_override=overrides)
    video = None
    try:
        wrapped = RslRlVecEnvAdapter(env, device="cpu")
        train_cfg = OmegaConf.to_container(cfg.algo, resolve=True)
        if not isinstance(train_cfg, dict):
            raise TypeError("algo must be a mapping")
        train_cfg["logger"] = "tensorboard"
        patch_rsl_rl_resume_state()
        runner = OnPolicyRunner(cast(Any, wrapped), train_cfg, log_dir=None, device="cpu")
        with policy_load_dim_guard(env_obs_dim=wrapped.num_obs, env_action_dim=wrapped.num_actions):
            runner.load(str(checkpoint), map_location="cpu")
        policy = runner.get_inference_policy(device="cpu")
        obs, _ = wrapped.reset()
        if render:
            video = DemoVideo(env, course, output_dir / f"scene_{course.scene_id}.mp4", fps=10)
        reason = "step_limit"
        route: RouteState = env.route_demo
        for step in range(MAX_STEPS):
            with torch.inference_mode():
                actions = policy(obs, stochastic_output=False)
            obs, _, done, _ = wrapped.step(actions.detach().clone())
            route = env.route_demo
            if video is not None and step % FRAME_STRIDE == 0:
                video.append(env)
            if bool(done[0]):
                reason = "robot_failure"
                break
            if route.contact_detected:
                reason = "marker_contact"
                break
            if route.min_marker_clearance <= 0:
                reason = "marker_clearance_violation"
                break
            if route.max_route_error > 0.65:
                reason = "route_deviation"
                break
            if route.follower.complete:
                reason = "completed"
                break
            if step % 500 == 0:
                p, _, speed, _ = measured_state(env)
                print(
                    f"Scene {course.scene_id}: step={step}, xy={p[:2].round(2).tolist()}, speed={speed:.2f}, waypoint={route.follower.waypoint_index}",
                    flush=True,
                )
        p, _, speed, yaw_rate = measured_state(env)
        if video is not None:
            video.append(env)
            video.finish(reason)
        result = {
            "scene": course.scene_id,
            "name": course.name,
            "result": reason,
            "completed": reason == "completed",
            "checkpoint": str(checkpoint),
            "waypoints": course.points,
            "marker": course.marker_center,
            "marker_radius_m": course.marker_radius if course.marker_center else None,
            "final_position": p.tolist(),
            "goal_error_m": math.dist(p[:2], course.goal),
            "final_planar_speed_mps": speed,
            "final_yaw_rate_radps": yaw_rate,
            "stationary_hold_steps": route.follower.settled_steps,
            "contact_detected": route.contact_detected,
            "min_conservative_marker_gap_m": route.min_marker_clearance
            if course.marker_center
            else None,
            "max_route_error_m": route.max_route_error,
            "steps": route.steps,
            "scored_time": None,
            "trajectory": route.positions,
            "video": str(video.path) if video is not None else None,
            "video_source_frames": len(video.frames) if video is not None else None,
            "video_exported_frames": video.exported_frames if video is not None else None,
        }
        (output_dir / f"scene_{course.scene_id}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        print(
            f"SCENE_RESULT {course.scene_id}: {reason}, goal_error={result['goal_error_m']:.3f}, speed={speed:.3f}",
            flush=True,
        )
        return result
    finally:
        if video is not None:
            video.close()
        env.close()
