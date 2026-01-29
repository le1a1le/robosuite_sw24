#原有的pkl数据处理管线：
#1、读 raw pkl（Trajectory）
#2、把 pkl["actions"] 当作 8D 物理 delta：[dpos(m)3, dquat(xyzw)4, grip_sign1]
#3、对动作做 clip / sign（例如 dpos clip 到 ±0.025，quat clip）
#4、把 quat 转 rot6d → 写到 zarr 的 action/delta（10D）
#5、用当前 robot_state 的 EE pose + delta 合成 action/pos（同样转 rot6d，10D）
#6、训练时 cfg.control.control_mode=delta 会加载 zarr 的 action/delta（10D）

#新增pkl数据处理管线
#训练直接使用控制器输入动作8D 
import argparse
import array
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import random
from typing import List

import numpy as np
import torch
import zarr
from src_BC.common.robot_state import filter_and_concat_robot_state
from numcodecs import Blosc, JSON
from tqdm import tqdm, trange
from src_BC.common.types import Trajectory
from src_BC.common.files import get_processed_path, get_raw_paths
from src_BC.visualization.render_mp4 import unpickle_data
from src_BC.common.geometry import (
    np_proprioceptive_quat_to_6d_rotation,
    np_action_quat_to_6d_rotation,
    np_apply_quat,
)
from src_BC.data_processing.utils import resize, resize_crop
from src_BC.data_processing.utils import clip_quat_xyzw_magnitude

from ipdb import set_trace as bp  # noqa

def _robot_state_quat_to_6d_multi(robot_state_quat: np.ndarray, n_arms: int) -> np.ndarray:
    """
    robot_state_quat:
      - 单臂: (T,14) -> (T,16)
      - 双臂: (T,28) -> (T,32)  (每臂 14 -> 16，再拼接)
    """
    if n_arms == 1:
        return np_proprioceptive_quat_to_6d_rotation(robot_state_quat)

    assert robot_state_quat.shape[-1] == 14 * n_arms, (
        f"Expect robot_state_quat last dim = {14*n_arms}, got {robot_state_quat.shape}"
    )
    rs = robot_state_quat.reshape(len(robot_state_quat), n_arms, 14)
    rs6_list = [np_proprioceptive_quat_to_6d_rotation(rs[:, i, :]) for i in range(n_arms)]
    return np.concatenate(rs6_list, axis=-1)


def _infer_n_arms_from_action_dim(action_dim: int, per_arm: int) -> int:
    if action_dim % per_arm != 0:
        raise ValueError(f"action_dim={action_dim} is not divisible by per_arm={per_arm}")
    return action_dim // per_arm

def _coerce_str_scalar(x, default: str = "") -> str:
    """
    将 task / pickle_file 这类字段强制规整成一个 python str
    - 如果是 list/tuple/np.ndarray：取第 0 个元素递归规整
    - 如果是 None：返回 default
    """
    if x is None:
        return default
    if isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return default
        return _coerce_str_scalar(x[0], default=default)
    return str(x)
# === Modified Function to Initialize Zarr Store with Full Dimensions ===
def initialize_zarr_store(out_path, full_data_shapes, chunksize=32):
    """
    Initialize the Zarr store with full dimensions for each dataset.
    """
    z = zarr.open(str(out_path), mode="w")
    z.attrs["time_created"] = datetime.now().astimezone().isoformat()

    # Define the compressor
    # compressor = Blosc(cname="zstd", clevel=9, shuffle=Blosc.BITSHUFFLE)
    compressor = Blosc(cname="lz4", clevel=5)

    # Initialize datasets with full shapes
    for name, shape, dtype in full_data_shapes:
        if "color_image" in name:  # Apply compression to image data
            z.create_dataset(
                name,
                shape=shape,
                dtype=dtype,
                chunks=(chunksize,) + shape[1:],
                compressor=compressor,
            )
        elif dtype == object:
            z.create_dataset(
            name,
            shape=shape,
            dtype=dtype,
            chunks=shape,
            object_codec=JSON(),
            )
        else:
            z.create_dataset(
            name, shape=shape, dtype=dtype, chunks=shape
            )

    return z


def process_pickle_file(
    pickle_path: Path,
    noop_threshold: float,
    calculate_pos_action_from_delta: bool = False,
    action_representation: str = "srcbc_delta_quat_physical",
):
    """
    Process a single pickle file and return processed data.
    """
    data: Trajectory = unpickle_data(pickle_path)
    obs = data["observations"]

    # ---------------- actions ----------------
    # Default (existing src_BC raw pkl format):
    #   pkl["actions"] is 8D physical delta action:
    #     [dpos(m)3, dquat_xyzw4, gripper_sign1]
    #
    # New option (robosuite controller-input space):
    #   use pkl["norm_delta7"] (or fallback to pkl["robosuite_env_actions"][:,:7]) to build 8D:
    #     [dpos_norm3, quat_input4, gripper_sign1]
    #   where the first 7 dims are exactly what was fed into OSC_QUAT BEFORE scale_action().
    assert action_representation in [
        "srcbc_delta_quat_physical",
        "osc_quat_input",
    ], f"Unknown action_representation: {action_representation}"

    if action_representation == "srcbc_delta_quat_physical":
        action_delta_quat = np.array(data["actions"], dtype=np.float32)
        if action_delta_quat.ndim != 2 or action_delta_quat.shape[-1] not in (8, 16):
            raise ValueError(f"Expect actions (T,8) or (T,16), got {action_delta_quat.shape}")
        n_arms = _infer_n_arms_from_action_dim(action_delta_quat.shape[-1], per_arm=8)
    else:
        # osc_quat_input
        if "norm_delta7" in data and data["norm_delta7"] is not None:
            norm_delta7 = np.asarray(data["norm_delta7"], dtype=np.float32)
            if norm_delta7.ndim != 2 or norm_delta7.shape[-1] not in (7, 14):
                raise ValueError(f"norm_delta7 must be (T,7) or (T,14), got {norm_delta7.shape}")
            n_arms = _infer_n_arms_from_action_dim(norm_delta7.shape[-1], per_arm=7)
        else:
            raise KeyError("osc_quat_input requires 'norm_delta7' in the trajectory pkl.")

        # gripper sign：优先用 data["actions"] 的每臂最后一维
        grip_sign = None
        if "actions" in data and data["actions"] is not None:
            a = np.asarray(data["actions"], dtype=np.float32)
            if a.ndim == 2 and a.shape[-1] in (8, 16):
                na = _infer_n_arms_from_action_dim(a.shape[-1], per_arm=8)
                if na != n_arms:
                    raise ValueError(f"n_arms mismatch: norm_delta7 says {n_arms}, actions says {na}")
                grip_sign = np.sign(a.reshape(len(a), n_arms, 8)[:, :, -1]).astype(np.float32)

        if grip_sign is None:
            # pico 的 robosuite_env_actions 是 mj_data.ctrl，不一定含夹爪 sign，这里默认 -1
            grip_sign = -np.ones((len(norm_delta7), n_arms), dtype=np.float32)

        action_delta_quat = np.concatenate(
            [norm_delta7.reshape(len(norm_delta7), n_arms, 7), grip_sign[:, :, None]],
            axis=-1,
        ).reshape(len(norm_delta7), n_arms * 8).astype(np.float32)

    # 对齐 obs / action 长度
    if len(obs) == len(action_delta_quat) + 1:
        # 常见：最后多一个 observation（收到最后一次 action 之后的 obs）
        obs = obs[:-1]
    elif len(action_delta_quat) == len(obs) + 1:
        # 你当前遇到的：最后多一个 action（通常是结束/多余动作）
        action_delta_quat = action_delta_quat[: len(obs)]
    elif len(obs) == len(action_delta_quat):
        pass
    else:
        raise ValueError(
            f"Observations and actions have different lengths: {len(obs)} vs {len(action_delta_quat)}"
        )
    # Extract the observations from the pickle file and convert to 6D rotation
    color_image1 = np.array([o["color_image1"] for o in obs], dtype=np.uint8)
    color_image2 = np.array([o["color_image2"] for o in obs], dtype=np.uint8)


    if "color_image0" in obs[0]:
        color_image0 = np.array([o["color_image0"] for o in obs], dtype=np.uint8)
    else:
        # 兼容旧数据：没有就补零（不影响训练，但会多一个通道）
        color_image0 = np.zeros_like(color_image1)

    assert (
        color_image1.shape == color_image2.shape
    ), "Color images have different shapes"

    if color_image1.shape[1:] != (240, 320, 3):
        # We only resize the wrist image to keep the gripper fingers in view
        color_image1 = resize(color_image1)

        # The front camera is also cropped as we don't need the edges
        color_image2 = resize_crop(color_image2)

    assert color_image1.shape[1:] == (
        240,
        320,
        3,
    ), f"Color image 1 has shape {color_image1.shape[1:]}"

    # robot_state: 单臂 dict 或 双臂 dict-of-dict
    if isinstance(obs[0]["robot_state"], dict):
        rs0 = obs[0]["robot_state"]
        if any(isinstance(v, dict) for v in rs0.values()):
            # 双臂：保持 key 顺序（与你保存时的 arm_order 一致）
            arm_order = list(rs0.keys())
            robot_state_quat = np.array(
                [
                    np.concatenate(
                        [filter_and_concat_robot_state(o["robot_state"][arm]) for arm in arm_order],
                        axis=-1,
                    )
                    for o in obs
                ],
                dtype=np.float32,
            )
            if len(arm_order) != n_arms:
                raise ValueError(f"n_arms mismatch: actions say {n_arms}, robot_state has {len(arm_order)} arms")
        else:
            robot_state_quat = np.array(
                [filter_and_concat_robot_state(o["robot_state"]) for o in obs],
                dtype=np.float32,
            )
    else:
        robot_state_quat = np.array([o["robot_state"] for o in obs], dtype=np.float32)

    robot_state_6d = _robot_state_quat_to_6d_multi(robot_state_quat, n_arms=n_arms)
    parts_poses = (
        np.array([o["parts_poses"] for o in obs], dtype=np.float32)
        if "parts_poses" in obs[0]
        else np.array([], dtype=np.float32)
    )
    if action_representation == "srcbc_delta_quat_physical":
        if n_arms == 1:
            action_delta_quat[:, :3] = np.clip(action_delta_quat[:, :3], -0.025, 0.025)
            action_delta_quat[:, 3:7] = clip_quat_xyzw_magnitude(action_delta_quat[:, 3:7], clip_mag=0.35)
            action_delta_quat[:, -1] = np.sign(action_delta_quat[:, -1])

            action_delta_6d = np_action_quat_to_6d_rotation(action_delta_quat)
        else:
            ad = action_delta_quat.reshape(len(action_delta_quat), n_arms, 8)
            for i in range(n_arms):
                ad[:, i, :3] = np.clip(ad[:, i, :3], -0.025, 0.025)
                ad[:, i, 3:7] = clip_quat_xyzw_magnitude(ad[:, i, 3:7], clip_mag=0.35)
                ad[:, i, -1] = np.sign(ad[:, i, -1])

            action_delta_6d = np.concatenate(
                [np_action_quat_to_6d_rotation(ad[:, i, :]) for i in range(n_arms)],
                axis=-1,
            )
    else:
        # osc_quat_input：保持 8D/16D，不做 rot6d
        action_delta_quat[:, -1] = np.sign(action_delta_quat[:, -1])
        action_delta_6d = action_delta_quat

    if calculate_pos_action_from_delta:
        if action_representation == "srcbc_delta_quat_physical":
            if n_arms == 1:
                action_pos = np.concatenate(
                    [
                        robot_state_quat[:, :3] + action_delta_quat[:, :3],
                        np_apply_quat(robot_state_quat[:, 3:7], action_delta_quat[:, 3:7]),
                        action_delta_quat[:, -1:],
                    ],
                    axis=1,
                )
                action_pos_6d = np_action_quat_to_6d_rotation(action_pos)
            else:
                per_arm_state_dim = 14
                action_pos_6d_list = []
                for i in range(n_arms):
                    rs = robot_state_quat[:, i*per_arm_state_dim:(i+1)*per_arm_state_dim]
                    ad = action_delta_quat[:, i*8:(i+1)*8]
                    action_pos = np.concatenate(
                        [
                            rs[:, :3] + ad[:, :3],
                            np_apply_quat(rs[:, 3:7], ad[:, 3:7]),
                            ad[:, -1:],
                        ],
                        axis=1,
                    )
                    action_pos_6d_list.append(np_action_quat_to_6d_rotation(action_pos))
                action_pos_6d = np.concatenate(action_pos_6d_list, axis=-1)

        else:
            # osc_quat_input: action_delta_quat = [dpos_norm3, quat_input4, grip] per arm
            if n_arms == 1:
                dpos_phys = action_delta_quat[:, :3] * 0.05
                quat_in = action_delta_quat[:, 3:7]
                qn = np.linalg.norm(quat_in, axis=-1, keepdims=True)
                quat_unit = np.where(
                    qn < 1e-8,
                    np.array([0, 0, 0, 1], dtype=np.float32),
                    quat_in / qn,
                ).astype(np.float32)

                action_pos = np.concatenate(
                    [
                        robot_state_quat[:, :3] + dpos_phys,
                        np_apply_quat(robot_state_quat[:, 3:7], quat_unit),
                        action_delta_quat[:, -1:],
                    ],
                    axis=1,
                )
                action_pos_6d = np_action_quat_to_6d_rotation(action_pos)
            else:
                per_arm_state_dim = 14
                action_pos_6d_list = []
                for i in range(n_arms):
                    rs = robot_state_quat[:, i*per_arm_state_dim:(i+1)*per_arm_state_dim]
                    ad = action_delta_quat[:, i*8:(i+1)*8]
                    dpos_phys = ad[:, :3] * 0.05
                    quat_in = ad[:, 3:7]
                    qn = np.linalg.norm(quat_in, axis=-1, keepdims=True)
                    quat_unit = np.where(
                        qn < 1e-8,
                        np.array([0, 0, 0, 1], dtype=np.float32),
                        quat_in / qn,
                    ).astype(np.float32)
                    action_pos = np.concatenate(
                        [
                            rs[:, :3] + dpos_phys,
                            np_apply_quat(rs[:, 3:7], quat_unit),
                            ad[:, -1:],
                        ],
                        axis=1,
                    )
                    action_pos_6d_list.append(np_action_quat_to_6d_rotation(action_pos))
                action_pos_6d = np.concatenate(action_pos_6d_list, axis=-1)
    else:
        raise NotImplementedError("This script only supports calculating position actions from delta actions.")

    if action_representation == "srcbc_delta_quat_physical":
        # Convert delta action to use 6D rotation (=> 10D)
        action_delta_6d = np_action_quat_to_6d_rotation(action_delta_quat)
    else:
        # Keep controller-input representation as-is (8D)
        action_delta_6d = action_delta_quat

    # Extract the rewards and skills from the pickle file
    reward = (
        np.array(data["rewards"], dtype=np.float32)
        if "rewards" in data
        else np.zeros(len(action_delta_6d))
    )
    skill = (
        np.array(data["skills"], dtype=np.float32)
        if "skills" in data
        else np.zeros_like(reward)
    )
    augment_states = (
        data["augment_states"] if "augment_states" in data else np.zeros_like(reward)
    )

    # Sanity check that all arrays are the same length
    assert len(robot_state_6d) == len(
        action_delta_6d
    ), f"Mismatch in {pickle_path}, lengths differ by {len(robot_state_6d) - len(action_delta_6d)}"

    # Extract the pickle file name as the path after `raw` in the path
    pickle_file = "/".join(pickle_path.parts[pickle_path.parts.index("raw") + 1 :])

    # task = data.get("task", data.get("furniture"))
    task = _coerce_str_scalar(data.get("task", data.get("furniture", "")), default="")

    processed_data = {
        "robot_state": robot_state_6d,
        "color_image0": color_image0,
        "color_image1": color_image1,
        "color_image2": color_image2,
        "action/delta": action_delta_6d,
        "action/pos": action_pos_6d,
        "reward": reward,
        "skill": skill,
        "augment_states": augment_states,
        "parts_poses": parts_poses,
        "episode_length": len(action_delta_6d),
        "task": task,
        "success": 1 if data["success"] == "partial_success" else int(data["success"]),
        "pickle_file": pickle_file,
    }

    return processed_data


def parallel_process_pickle_files(
    pickle_paths,
    noop_threshold,
    num_threads,
    calculate_pos_action_from_delta=False,
    action_representation: str = "srcbc_delta_quat_physical",
):
    """
    Process all pickle files in parallel and aggregate results.
    """
    # Initialize empty data structures to hold aggregated data
    aggregated_data = {
        "robot_state": [],
            "color_image0": [],
        "color_image1": [],
        "color_image2": [],
        "action/delta": [],
        "action/pos": [],
        "reward": [],
        "skill": [],
        "augment_states": [],
        "parts_poses": [],
        "episode_ends": [],
        "task": [],
        "success": [],
        "pickle_file": [],
    }

    def aggregate_data(data):
        for key in data:
            if key == "episode_length":
                # Calculate and append to episode_ends
                last_end = (
                    aggregated_data["episode_ends"][-1]
                    if len(aggregated_data["episode_ends"]) > 0
                    else 0
                )
                aggregated_data["episode_ends"].append(last_end + data[key])
            else:
                aggregated_data[key].append(data[key])

    if num_threads == 1:
        # Run synchronous version
        for path in tqdm(pickle_paths, desc="Processing files"):
            data = process_pickle_file(
                path,
                noop_threshold,
                calculate_pos_action_from_delta=calculate_pos_action_from_delta,
                action_representation=action_representation,
            )
            aggregate_data(data)
    else:
        # Run threaded version
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(
                    process_pickle_file,
                    path,
                    noop_threshold,
                    calculate_pos_action_from_delta,
                    action_representation,
                )
                for path in pickle_paths
            ]
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Processing files"
            ):
                data = future.result()
                aggregate_data(data)

    # Convert lists to numpy arrays for numerical data
    for key in tqdm(
        [
            "robot_state",
            "color_image0",
            "color_image1",
            "color_image2",
            "action/delta",
            "action/pos",
            "reward",
            "skill",
            "parts_poses",
            "augment_states",
        ],
        desc="Converting lists to numpy arrays",
    ):
        aggregated_data[key] = np.concatenate(aggregated_data[key])

    aggregated_data["task"] = np.asarray(
        [_coerce_str_scalar(x, default="") for x in aggregated_data["task"]],
        dtype=object,
    )
    aggregated_data["pickle_file"] = np.asarray(
        [_coerce_str_scalar(x, default="") for x in aggregated_data["pickle_file"]],
        dtype=object,
    )
    return aggregated_data


def write_to_zarr_store(z, key, value):
    """
    Function to write data to a Zarr store.
    """
    z[key][:] = value


def parallel_write_to_zarr(z, aggregated_data, num_threads):
    """
    Write aggregated data to the Zarr store in parallel.
    """
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = []
        for key, value in aggregated_data.items():
            # Schedule the writing of each dataset
            futures.append(executor.submit(write_to_zarr_store, z, key, value))

        # Wait for all futures to complete and track progress
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Writing to Zarr store"
        ):
            future.result()


# === Entry Point of the Script ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controller",
        "-c",
        type=str,
        required=True,
        choices=["osc", "diffik"],
    )
    parser.add_argument(
        "--domain",
        "-d",
        type=str,
        choices=["sim", "real", "distillation"],
        required=True,
    )
    parser.add_argument(
        "--task",
        "-f",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--source",
        "-s",
        type=str,
        choices=["scripted", "rollout", "teleop", "augmentation"],
        required=True,
    )
    parser.add_argument(
        "--randomness",
        "-r",
        type=str,
        choices=["low", "low_perturb", "med", "med_perturb", "high", "high_perturb"],
        required=True,
    )
    parser.add_argument(
        "--demo-outcome",
        "-o",
        type=str,
        choices=["success", "failure", "partial_success"],
        required=True,
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=None,
    )
    parser.add_argument("--output-suffix", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--randomize-order", action="store_true")
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--n-cpus", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument(
        "--action-representation",
        type=str,
        default="srcbc_delta_quat_physical",
        choices=["srcbc_delta_quat_physical", "osc_quat_input"],
        help=(
            "How to interpret actions in raw trajectory pkl. "
            "srcbc_delta_quat_physical: use pkl['actions'] as 8D physical (dpos[m], dquat, grip). "
            "osc_quat_input: build 8D controller-input actions from pkl['norm_delta7']/pkl['robosuite_env_actions'] "
            "(dpos_norm, quat_input, grip_sign)."
        ),
    )
    args = parser.parse_args()

    assert not args.randomize_order or args.offset == 0, "Cannot offset with randomize"

    pickle_paths: List[Path] = sorted(
        get_raw_paths(
            controller=args.controller,
            domain=args.domain,
            task=args.task,
            demo_source=args.source,
            randomness=args.randomness,
            demo_outcome=args.demo_outcome,
            suffix=args.suffix,
        )
    )

    total_files = len(pickle_paths)

    if args.randomize_order:
        print(f"Using random seed: {args.random_seed}")
        random.seed(args.random_seed)
        random.shuffle(pickle_paths)
    start = args.offset
    end = (
        args.offset + args.max_files
        if args.max_files is not None
        else len(pickle_paths)
    )
    pickle_paths = pickle_paths[start:end]

    print(f"Found {len(pickle_paths)} pickle files")

    output_path = get_processed_path(
        controller=args.controller,
        domain=args.domain,
        task=args.task,
        demo_source=args.source,
        randomness=args.randomness,
        demo_outcome=args.demo_outcome,
        suffix=args.output_suffix,
    )

    print(f"Output path: {output_path}")

    if output_path.exists() and not args.overwrite:
        raise ValueError(
            f"Output path already exists: {output_path}. Use --overwrite to overwrite."
        )

    # Process all pickle files
    chunksize = args.chunk_size
    noop_threshold = 0.0
    n_cpus = min(os.cpu_count(), args.n_cpus)

    print(
        f"Processing pickle files with {n_cpus} CPUs, chunksize={chunksize}, noop_threshold={noop_threshold}\n"
        f"randomize_order={args.randomize_order}, random_seed={args.random_seed}\n"
        f"from file nr. {start} to {end} out of {total_files}"
    )

    all_data = parallel_process_pickle_files(
        pickle_paths,
        noop_threshold,
        n_cpus,
        calculate_pos_action_from_delta=True,
        action_representation=args.action_representation,
    )

    # Define the full shapes for each dataset
    full_data_shapes = [
        # These are of length: number of timesteps
        ("robot_state", all_data["robot_state"].shape, np.float32),
        ("color_image0", all_data["color_image0"].shape, np.uint8), 
        ("color_image1", all_data["color_image1"].shape, np.uint8), 
        ("color_image2", all_data["color_image2"].shape, np.uint8),
        ("action/delta", all_data["action/delta"].shape, np.float32),
        ("action/pos", all_data["action/pos"].shape, np.float32),
        ("parts_poses", all_data["parts_poses"].shape, np.float32),
        ("reward", all_data["reward"].shape, np.float32),
        ("skill", all_data["skill"].shape, np.float32),
        ("augment_states", all_data["augment_states"].shape, np.float32),
        # These are of length: number of episodes
        ("episode_ends", (len(all_data["episode_ends"]),), np.uint32),
        ("task", (len(all_data["task"]),), str),
        ("success", (len(all_data["success"]),), np.uint8),
        ("pickle_file", (len(all_data["pickle_file"]),), str),
    ]

    # Initialize Zarr store with full dimensions
    z = initialize_zarr_store(output_path, full_data_shapes, chunksize=chunksize)

    # Write the data to the Zarr store
    it = tqdm(all_data)
    for name in it:
        it.set_description(f"Writing data to zarr: {name}")
        dataset = z[name]
        data = all_data[name]

        for i in trange(0, len(data), chunksize, desc="Writing chunks", leave=False):
            dataset[i : i + chunksize] = data[i : i + chunksize]

    # Update final metadata
    z.attrs["time_finished"] = datetime.now().astimezone().isoformat()
    z.attrs["noop_threshold"] = noop_threshold
    z.attrs["chunksize"] = chunksize
    z.attrs["rotation_mode"] = (
        "rot_6d"
        if args.action_representation == "srcbc_delta_quat_physical"
        else "osc_quat_input"
    )
    z.attrs["n_episodes"] = len(z["episode_ends"])
    z.attrs["n_timesteps"] = len(z["action/delta"])
    z.attrs["mean_episode_length"] = round(
        len(z["action/delta"]) / len(z["episode_ends"])
    )
    z.attrs["calculated_pos_action_from_delta"] = True
    z.attrs["action_representation"] = args.action_representation
    z.attrs["randomize_order"] = args.randomize_order
    z.attrs["random_seed"] = args.random_seed
    z.attrs["demo_source"] = args.source
    z.attrs["controller"] = args.controller
    z.attrs["domain"] = args.domain if args.domain == "real" else "sim"
    z.attrs["task"] = args.task
    z.attrs["randomness"] = args.randomness
    z.attrs["demo_outcome"] = args.demo_outcome
    z.attrs["suffix"] = args.suffix


#python src_BC/data_processing/process_pickles.py   --controller osc --domain sim --task lift --source teleop --randomness low --demo-outcome success   --action-representation osc_quat_input   --overwrite
