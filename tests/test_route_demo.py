import math
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from unilab.assets import ASSETS_ROOT_PATH
from unilab.tasks.locomotion.wheelbipe_v14 import route_demo
from unilab.tasks.locomotion.wheelbipe_v14.route_navigation import make_courses
from unilab.utils.sim2sim import extract_contract_snapshot, resolve_sim2sim_config


@pytest.mark.parametrize("course", make_courses(), ids=lambda course: str(course.scene_id))
def test_course_config_retains_saved_policy_contract_and_disables_episode_restart(tmp_path, course):
    config_dir = Path(__file__).resolve().parents[1] / "src/unilab/conf/ppo"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        saved = compose(
            config_name="config",
            overrides=[
                "task=wheelbipe_v14_flat/mjwarp",
                "algo.actor.hidden_dims=[128,64]",
                "algo.critic.hidden_dims=[128,64]",
                "algo.num_steps_per_env=16",
                "env.actions.motors.observation_noise=false",
            ],
        )
    previous_fragment = str(tmp_path / "existing.xml")
    OmegaConf.update(saved, "env.scene.fragment_files", [previous_fragment], force_add=True)
    OmegaConf.save(saved, tmp_path / "config.yaml", resolve=True)
    original_contract = extract_contract_snapshot(saved)
    fragment = tmp_path / f"course_{course.scene_id}.xml"

    actual = route_demo.course_config(tmp_path / "model_100.pt", course, fragment)

    resolve_sim2sim_config(tmp_path, actual, strict=True)
    assert extract_contract_snapshot(actual) == original_contract
    assert actual.training.sim_backend == "mujoco"
    assert actual.training.device == "cpu"
    assert actual.env.manager_torch_device == "cpu"
    assert actual.algo.num_envs == 1
    assert actual.env.auto_reset is False
    assert actual.env.terminations.time_out is None
    assert actual.env.terminations.fallen == saved.env.terminations.fallen
    assert actual.env.events.reset_robot.params.scene_id == course.scene_id
    assert str(actual.env.events.reset_robot.func).endswith(".reset_route_robot")
    assert str(actual.env.events.advance_commands.func).endswith(".advance_route_commands")
    assert list(actual.env.scene.fragment_files) == [previous_fragment, str(fragment)]
    assert extract_contract_snapshot(OmegaConf.load(tmp_path / "config.yaml")) == original_contract


@pytest.mark.parametrize("course", make_courses(), ids=lambda course: str(course.scene_id))
def test_course_scene_compiles_and_marker_sensor_distinguishes_actual_contact(tmp_path, course):
    fragment = tmp_path / "course.xml"
    route_demo.write_course_fragment(course, fragment)
    root = ET.Element("mujoco")
    ET.SubElement(
        root,
        "include",
        file=str(ASSETS_ROOT_PATH / "robots/wheelbipe_v14/scene_flat.xml"),
    )
    ET.SubElement(root, "include", file=str(fragment))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    visual_ids = [i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("route_")]
    assert visual_ids
    assert not model.geom_contype[visual_ids].any()
    assert not model.geom_conaffinity[visual_ids].any()

    marker_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "course_marker")
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "course_marker_contact")
    if course.marker_center is None:
        assert marker_id == sensor_id == -1
        return

    assert marker_id >= 0 and sensor_id >= 0
    robot_id = model.geom("base_link_collision_0").id
    floor_id = model.geom("floor").id

    def collision_enabled(first, second):
        return bool(
            (model.geom_contype[first] & model.geom_conaffinity[second])
            or (model.geom_contype[second] & model.geom_conaffinity[first])
        )

    assert collision_enabled(marker_id, robot_id)
    assert not collision_enabled(marker_id, floor_id)
    assert not data.sensor("course_marker_contact").data.any()

    # Move the real robot into the marker: its dedicated sensor must detect
    # contact independently of the always-present wheel/floor contacts.
    data.qpos[:2] = course.marker_center
    mujoco.mj_forward(model, data)
    assert data.sensor("course_marker_contact").data.any()


def _motor():
    return SimpleNamespace(
        command=torch.ones((1, 3), dtype=torch.float64),
        height_command=torch.zeros(1, dtype=torch.float64),
        heading_env=torch.ones(1, dtype=torch.bool),
        standing_env=torch.ones(1, dtype=torch.bool),
        special=torch.ones(1, dtype=torch.int64),
        ground_start=torch.ones(1, dtype=torch.bool),
        zero_torque_until=torch.ones(1, dtype=torch.float64),
        command_remaining=torch.zeros(1, dtype=torch.float64),
        age=torch.zeros(1, dtype=torch.float64),
        observation_cache=object(),
    )


def test_marker_contact_latches_and_stops_external_guidance():
    course = make_courses()[0]
    motor = _motor()
    follower = Mock()
    route = route_demo.RouteState(course, follower, steps=route_demo.WARMUP_STEPS)
    backend = SimpleNamespace(
        get_base_pos=lambda: np.asarray([[*course.start, 0.38]]),
        get_base_quat=lambda: np.asarray([[math.sqrt(0.5), 0, 0, math.sqrt(0.5)]]),
        get_base_lin_vel=lambda: np.zeros((1, 3)),
        get_base_ang_vel=lambda: np.zeros((1, 3)),
        get_sensor_data=Mock(side_effect=[np.ones((1, 1)), np.zeros((1, 1))]),
    )
    env = SimpleNamespace(
        route_demo=route,
        backend=backend,
        action_manager=SimpleNamespace(get_term=lambda name: motor),
    )

    route_demo.advance_route_commands(env)
    assert route.contact_detected
    torch.testing.assert_close(motor.command, torch.zeros_like(motor.command))
    motor.command[:] = 0.5
    route_demo.advance_route_commands(env)

    assert route.contact_detected
    torch.testing.assert_close(motor.command, torch.zeros_like(motor.command))
    follower.update.assert_not_called()


def test_reset_stages_nominal_start_and_zero_velocity_for_policy_stabilization():
    course = make_courses()[2]
    motor = _motor()
    motor.home = torch.tensor([0, 0, 0.38, 1, 0, 0, 0, 0.2, -0.3], dtype=torch.float64)
    motor.home_velocity = torch.zeros(8, dtype=torch.float64)
    motor.reset_simulation = Mock()
    original_home = motor.home.clone()
    entity = SimpleNamespace(
        write_root_link_pose_to_sim=Mock(),
        write_root_link_velocity_to_sim=Mock(),
        write_joint_state_to_sim=Mock(),
    )
    env = SimpleNamespace(
        num_envs=1,
        scene={"robot": entity},
        action_manager=SimpleNamespace(get_term=lambda name: motor),
    )
    env_ids = torch.tensor([0])

    route_demo.reset_route_robot(env, env_ids, course.scene_id)

    motor.reset_simulation.assert_called_once_with(env_ids)
    pose = entity.write_root_link_pose_to_sim.call_args.args[0]
    expected_pose = torch.tensor(
        [
            [
                *course.start,
                0.38,
                math.cos(course.start_yaw / 2),
                0,
                0,
                math.sin(course.start_yaw / 2),
            ]
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(pose, expected_pose)
    torch.testing.assert_close(
        entity.write_root_link_velocity_to_sim.call_args.args[0],
        torch.zeros((1, 6), dtype=pose.dtype),
    )
    position, velocity = entity.write_joint_state_to_sim.call_args.args
    torch.testing.assert_close(position, original_home[7:].reshape(1, -1))
    torch.testing.assert_close(velocity, torch.zeros((1, 2), dtype=pose.dtype))
    torch.testing.assert_close(motor.home, original_home)
    torch.testing.assert_close(motor.command, torch.zeros_like(motor.command))
    assert env.route_demo.course == course
    assert env.route_demo.steps == 0
    assert not env.route_demo.contact_detected
