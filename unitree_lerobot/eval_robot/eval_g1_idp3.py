"""
iDP3 (Improved-3D-Diffusion-Policy) evaluation on the Unitree G1 robot.

Refer to:
    unitree_lerobot/eval_robot/eval_g1.py          (robot control structure)
    Improved-3D-Diffusion-Policy/deploy.py          (iDP3 policy inference)

Python 3.8 compatible. Run inside the iDP3 conda env (Python 3.8) after:
    pip install unitree_sdk2py casadi pin==3.7.0
and adding unitree_lerobot repo root to sys.path (see UNITREE_LEROBOT_PATH below).
"""

import sys
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

# --- Point unitree_lerobot repo root so its submodules are importable
# without pip-installing the package (which would pull in lerobot==3.10).
# Update this path to wherever unitree_lerobot is checked out.
UNITREE_LEROBOT_PATH = "/home/luke/MSMD/repos/unitree/unitree_lerobot"
if UNITREE_LEROBOT_PATH not in sys.path:
    sys.path.insert(0, UNITREE_LEROBOT_PATH)

import logging_mp
logging_mp.basicConfig(level=logging_mp.INFO)

import time
import pathlib
import numpy as np
import torch
import cv2
import dill
import hydra
from collections import deque
from typing import Union
from omegaconf import OmegaConf
from multiprocessing.sharedctypes import SynchronizedArray

# Must be registered before any iDP3 config is loaded (used in training configs).
OmegaConf.register_new_resolver("eval", eval, replace=True)

import logging_mp

logger_mp = logging_mp.getLogger(__name__)

from teleimager.image_client import ImageClient as TeleImageClient

from diffusion_policy_3d.common.g1_action_util import split_action

from unitree_lerobot.eval_robot.make_robot import (
    setup_image_client,
    setup_robot_interface,
    process_images_and_observations,
)


# ---------------------------------------------------------------------------
# Inlined from unitree_lerobot.eval_robot.utils.utils — that module imports
# lerobot (Python 3.10 only), so we copy the three helpers we need here.
# ---------------------------------------------------------------------------

def to_list(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().ravel().tolist()
    if isinstance(x, np.ndarray):
        return x.ravel().tolist()
    return list(x) if isinstance(x, (list, tuple)) else [x]


def to_scalar(x):
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().ravel()[0].item())
    if isinstance(x, np.ndarray):
        return float(x.ravel()[0])
    return float(x[0]) if isinstance(x, (list, tuple)) else float(x)


def cleanup_resources(image_info):
    logger_mp.info("Cleaning up shared memory resources.")
    for shm in image_info["shm_resources"]:
        if shm:
            shm.close()
            shm.unlink()


# ---------------------------------------------------------------------------
# iDP3 policy loading
# ---------------------------------------------------------------------------

def load_idp3_policy(checkpoint_path: Union[str, pathlib.Path], device: torch.device):
    """Load an iDP3 policy directly from a checkpoint file."""
    checkpoint_path = pathlib.Path(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", pickle_module=dill)
    workspace_cls = hydra.utils.get_class(payload["cfg"]._target_)
    workspace = workspace_cls(payload["cfg"])
    workspace.load_checkpoint(checkpoint_path)
    use_ema = getattr(payload["cfg"].training, "use_ema", False)
    policy = workspace.ema_model if use_ema else workspace.model
    return policy.eval().to(device)


# ---------------------------------------------------------------------------
# Point cloud generation
# ---------------------------------------------------------------------------

def depth_to_pointcloud(
    depth_mm: np.ndarray,
    color_rgb: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    z_near: float = 0.1,
    z_far: float = 1.5,
    num_points: int = 4096,
) -> np.ndarray:
    """Backproject uint16 depth (mm) + RGB color into an [N, 6] xyzrgb point cloud.

    Intrinsics (fx, fy, cx, cy) must exactly match those used during training.
    """
    H, W = depth_mm.shape
    depth_m = depth_mm.astype(np.float32) / 1000.0
    mask = (depth_m > z_near) & (depth_m < z_far)

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    x = (uu - cx) * depth_m / fx
    y = (vv - cy) * depth_m / fy
    z = depth_m

    color_f = color_rgb.astype(np.float32) / 255.0
    xyzrgb = np.stack([x, y, z, color_f[..., 0], color_f[..., 1], color_f[..., 2]], axis=-1)
    valid = xyzrgb[mask]

    M = len(valid)
    if M == 0:
        return np.zeros((num_points, 6), dtype=np.float32)

    rng = np.random.default_rng()
    idx = (
        rng.choice(M, num_points, replace=False)
        if M >= num_points
        else rng.choice(M, num_points, replace=True)
    )
    return valid[idx].astype(np.float32)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

@hydra.main(config_path="configs", config_name="eval_g1_idp3", version_base=None)
def main(cfg: OmegaConf):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger_mp.info("Using device: %s", device)
    logger_mp.info("Loading policy from: %s", cfg.checkpoint_path)
    policy = load_idp3_policy(cfg.checkpoint_path, device)

    obs_horizon = cfg.robot.obs_horizon
    obs_buffer_pos = deque(maxlen=obs_horizon)
    obs_buffer_cloud = deque(maxlen=obs_horizon)

    image_info = None
    depth_client = None
    arm_ctrl = None
    try:
        # --- Setup ---
        image_info = setup_image_client(cfg.robot)
        robot_interface = setup_robot_interface(cfg.robot)
        depth_client = TeleImageClient(host=cfg.robot.img_server_ip, request_bgr=False)

        arm_ctrl = robot_interface["arm_ctrl"]
        arm_ik = robot_interface["arm_ik"]
        ee_shared_mem = robot_interface["ee_shared_mem"]
        arm_dof = robot_interface["arm_dof"]
        ee_dof = robot_interface["ee_dof"]
        right_arm_dof = arm_dof // 2  # 7 for G1_29

        tv_img_array = image_info["tv_img_array"]
        wrist_img_array = image_info["wrist_img_array"]
        tv_img_shape = image_info["tv_img_shape"]
        wrist_img_shape = image_info["wrist_img_shape"]
        is_binocular = image_info["is_binocular"]
        has_wrist_cam = image_info["has_wrist_cam"]

        # Home both arms before prompting the user.
        arm_ctrl.ctrl_dual_arm(np.zeros(arm_dof), np.zeros(arm_dof))

        user_input = input("Enter 's' to start the evaluation: ")
        if user_input.lower() != "s":
            logger_mp.info("Aborted by user.")
            return

        logger_mp.info("Starting evaluation loop at %s Hz.", cfg.robot.frequency)
        while True:
            loop_start = time.perf_counter()

            # 1. Read observations ------------------------------------------------
            observation, current_arm_q = process_images_and_observations(
                tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape,
                is_binocular, has_wrist_cam, arm_ctrl,
            )
            # Head camera: left half of binocular strip, BGR uint8 (H, W, 3).
            color_bgr = observation["observation.images.cam_left_high"].numpy()
            color_rgb = color_bgr[..., ::-1].copy()  # BGR → RGB to match training data

            raw_depth = depth_client.get_head_depth_frame()  # (H_d, W_d) uint16 mm
            if raw_depth is not None:
                if raw_depth.shape != color_bgr.shape[:2]:
                    raw_depth = cv2.resize(
                        raw_depth,
                        (color_bgr.shape[1], color_bgr.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(np.uint16)
            else:
                raw_depth = np.zeros(color_bgr.shape[:2], dtype=np.uint16)

            cloud = depth_to_pointcloud(
                raw_depth,
                color_rgb,
                fx=cfg.camera.fx,
                fy=cfg.camera.fy,
                cx=cfg.camera.cx,
                cy=cfg.camera.cy,
                z_near=cfg.camera.z_near,
                z_far=cfg.camera.z_far,
                num_points=cfg.robot.num_points,
            )

            # Agent pos: [left_arm(7) | right_arm(7) | left_hand(6) | right_hand(6)]
            with ee_shared_mem["lock"]:
                hand_state = np.array(ee_shared_mem["state"][:])
            left_hand_state = hand_state[:ee_dof]
            right_hand_state = hand_state[ee_dof:]
            agent_pos = np.concatenate([
                current_arm_q[:right_arm_dof],   # left arm
                current_arm_q[right_arm_dof:],   # right arm
                left_hand_state,
                right_hand_state,
            ]).astype(np.float32)                # (26,)

            obs_buffer_pos.append(agent_pos)
            obs_buffer_cloud.append(cloud)
            # Pad the buffer on the first step by repeating the initial observation.
            while len(obs_buffer_pos) < obs_horizon:
                obs_buffer_pos.appendleft(agent_pos)
                obs_buffer_cloud.appendleft(cloud)

            obs_dict = {
                # [1, obs_horizon, 26]
                "agent_pos": torch.from_numpy(
                    np.stack(list(obs_buffer_pos))
                ).unsqueeze(0).to(device),
                # [1, obs_horizon, num_points, 6]
                "point_cloud": torch.from_numpy(
                    np.stack(list(obs_buffer_cloud))
                ).unsqueeze(0).to(device),
            }

            # 2. Policy inference -------------------------------------------------
            with torch.no_grad():
                result = policy(obs_dict)
            # result["action"]: [1, n_action_steps, 26]
            action_list = result["action"][0].cpu().numpy()

            # 3. Execute action chunk ---------------------------------------------
            for action in action_list:
                left_arm_action, right_arm_action, left_hand_action, right_hand_action = split_action(action)

                full_arm_cmd = np.concatenate([left_arm_action, right_arm_action])
                # solve_tau requires pinocchio; falls back to zero feedforward
                # (pure position PD control) when pinocchio is not available.
                tau = arm_ik.solve_tau(full_arm_cmd) if arm_ik is not None else np.zeros(arm_dof)
                arm_ctrl.ctrl_dual_arm(full_arm_cmd, tau)

                if isinstance(ee_shared_mem["left"], SynchronizedArray):
                    ee_shared_mem["left"][:] = to_list(left_hand_action)
                else:
                    ee_shared_mem["left"].value = to_scalar(left_hand_action)

                if isinstance(ee_shared_mem["right"], SynchronizedArray):
                    ee_shared_mem["right"][:] = to_list(right_hand_action)
                else:
                    ee_shared_mem["right"].value = to_scalar(right_hand_action)

            time.sleep(max(0.0, 1.0 / cfg.robot.frequency - (time.perf_counter() - loop_start)))

    except KeyboardInterrupt:
        logger_mp.info("Interrupted by user.")
    except Exception as e:
        logger_mp.error("Evaluation error: %s", e)
        raise
    finally:
        if arm_ctrl is not None:
            try:
                arm_ctrl.ctrl_dual_arm_go_home()
            except Exception as e:
                logger_mp.error("Failed to go home: %s", e)
        if depth_client is not None:
            try:
                depth_client.close()
            except Exception as e:
                logger_mp.error("Failed to close depth client: %s", e)
        if image_info is not None:
            cleanup_resources(image_info)


if __name__ == "__main__":
    main()
