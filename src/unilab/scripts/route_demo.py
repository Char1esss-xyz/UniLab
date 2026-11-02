"""Run the fixed three-scene route demo with the latest local policy."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def _write_outputs(output: Path, checkpoint: Path, results: list[dict]) -> None:
    import imageio_ffmpeg

    videos = [Path(row["video"]) for row in results]
    concat = output / "videos.txt"
    concat.write_text("".join(f"file '{path.as_posix()}'\n" for path in videos))
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output / "route_demo.mp4"),
        ],
        check=True,
    )
    lines = [
        "# 固定路线测试 demo",
        "",
        f"模型：`{checkpoint}`",
        "",
        "使用 CPU MuJoCo，三个场景分别重置到起点，导航给速度指令，PPO 策略实际驱动机器人；没有计时成绩。",
        "",
        "① 向前 5 m 后右转 5 m；② 直线 5 m；③ 起终点横向相距 2 m，绕过纵向 5 m 处的标志物，顶部转弯半径 1 m。",
        "",
        "图中未给尺寸：固定标志物半径 0.15 m、高 0.6 m；① 标志物位于转角内侧 0.75 m。终点距离 ≤0.20 m、实际平面速度 ≤0.08 m/s、偏航角速度 ≤0.10 rad/s，连续保持 50 控制步才算完成。",
        "",
        "| 场景 | 结果 | 终点误差 | 最终速度 | 标志物接触 |",
        "|---|---|---:|---:|---|",
    ]
    for row in results:
        lines.append(
            f"| {row['scene']} | {row['result']} | {row['goal_error_m']:.3f} m | {row['final_planar_speed_mps']:.3f} m/s | {'有' if row['contact_detected'] else '无'} |"
        )
    lines += [
        "",
        "三段合并视频：`route_demo.mp4`；分场景视频与真实轨迹分别为 `scene_N.mp4`、`scene_N.json`。",
        "",
        "视频为机器人后方跟随视角；左上角仅显示发送给策略的目标前进速度和偏航角速度，右上角为俯视图。成功场景的最后连续终点等待仅保留首 1 秒和末 2 秒；行驶过程、失败录像及实际 50 步停稳判定均保留。",
        "",
        "保留模型的物理参数随机化、噪声和延迟；固定起始姿态和导航命令替代训练时的随机命令、推力和外力调度。",
        "",
        "碰撞检查包含物理接触传感器（每控制步读取）和机器人半径 0.45 m 的保守平面净距；不是完整连续时间碰撞证明。偏离路线 0.65 m、跌倒、接触或达到 6000 步资源上限会判失败，不会自动重置后继续记成功。",
        "",
        "运行：`uv run --no-sync python -m unilab.scripts.route_demo`。可用 `--checkpoint /absolute/path/model.pt` 指定权重；场景和判定均固定。",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, help="Defaults to the newest saved resumed model"
    )
    args = parser.parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    import torch

    from unilab.tasks.locomotion.wheelbipe_v14.route_demo import run_course
    from unilab.tasks.locomotion.wheelbipe_v14.route_navigation import make_courses

    root = Path(__file__).resolve().parents[3]
    if args.checkpoint is None:
        candidates = list((root / "logs/autodl_resume/WheelbipeV14Flat").glob("*/model_*.pt"))
        if not candidates:
            parser.error("No saved model found; provide --checkpoint")
        checkpoint = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    else:
        checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    output = (
        root
        / "logs/route_demo"
        / datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d_%H-%M-%S")
    )
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"CHECKPOINT {checkpoint}\nOUTPUT {output}", flush=True)
    results = []
    for course in make_courses():
        results.append(run_course(checkpoint, course, output))
        (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    _write_outputs(output, checkpoint, results)
    print(f"RESULTS {output / 'results.json'}", flush=True)
    print(f"VIDEO {output / 'route_demo.mp4'}", flush=True)


if __name__ == "__main__":
    main()
