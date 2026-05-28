"""'
Refer to:   lerobot/lerobot/scripts/eval.py
            lerobot/lerobot/scripts/econtrol_robot.py
            lerobot/robot_devices/control_utils.py
"""

import time
import numpy as np

from multiprocessing.sharedctypes import SynchronizedArray
from lerobot.configs import parser
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from unitree_lerobot.eval_robot.make_robot import (
    setup_image_client,
    setup_robot_interface,
    process_images_and_observations,
)
from unitree_lerobot.eval_robot.utils.utils import cleanup_resources, EvalRealConfig

from unitree_lerobot.eval_robot.utils.rerun_visualizer import RerunLogger, visualization_data
from unitree_lerobot.eval_robot.utils.utils import to_list, to_scalar

import logging_mp

logger_mp = logging_mp.getLogger(__name__)


@parser.wrap()
def replay_main(cfg: EvalRealConfig):
    logger_mp.info(f"Arguments: {cfg}")

    if cfg.visualization:
        rerun_logger = RerunLogger()

    image_info = setup_image_client(cfg)
    robot_interface = setup_robot_interface(cfg)

    """The main control and evaluation loop."""
    # Unpack interfaces for convenience
    arm_ctrl, arm_ik, ee_shared_mem, arm_dof, ee_dof = (
        robot_interface[key] for key in ["arm_ctrl", "arm_ik", "ee_shared_mem", "arm_dof", "ee_dof"]
    )
    tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape, is_binocular, has_wrist_cam = (
        image_info[key]
        for key in [
            "tv_img_array",
            "wrist_img_array",
            "tv_img_shape",
            "wrist_img_shape",
            "is_binocular",
            "has_wrist_cam",
        ]
    )

    logger_mp.info(f"Starting evaluation loop at {cfg.frequency} Hz.")

    dataset = LeRobotDataset(repo_id=cfg.repo_id, root=cfg.root, episodes=[cfg.episodes])
    actions = dataset.hf_dataset.select_columns("action")

    # Dataset layout: [right_arm(arm_dof//2), right_ee(ee_dof)]
    # ctrl_dual_arm expects full 14-DOF; hold left arm at current position.
    right_arm_dof = arm_dof // 2

    # Override the controller's default np.zeros(14) target immediately so the
    # left arm is not driven to the home pose before the user presses 's'.
    arm_ctrl.ctrl_dual_arm(
        np.concatenate([arm_ctrl.get_current_dual_arm_q()[:right_arm_dof], np.zeros(right_arm_dof)]),
        np.zeros(arm_dof),
    )

    try:
        user_input = input("Please enter the start signal (enter 's' to start the subsequent program):")
        if user_input.lower() == "s":
            logger_mp.info("Homing right arm...")
            current_q = arm_ctrl.get_current_dual_arm_q()
            home_pose = np.concatenate([current_q[:right_arm_dof], np.zeros(right_arm_dof)])
            tau = arm_ik.solve_tau(home_pose)
            arm_ctrl.ctrl_dual_arm(home_pose, tau)
            for _ in range(100):
                if np.all(np.abs(arm_ctrl.get_current_dual_arm_q()[right_arm_dof:]) < 0.05):
                    break
                time.sleep(0.05)
            logger_mp.info("Right arm at home.")
            for idx in range(dataset.num_frames):
                loop_start_time = time.perf_counter()

                right_ee_state = np.array([])
                action_np = actions[idx]["action"].numpy()

                # exec action — hold left arm, move right arm
                right_arm_action = action_np[:right_arm_dof]
                full_arm_cmd = np.concatenate([arm_ctrl.get_current_dual_arm_q()[:right_arm_dof], right_arm_action])
                tau = arm_ik.solve_tau(full_arm_cmd)
                arm_ctrl.ctrl_dual_arm(full_arm_cmd, tau)
                logger_mp.info(f"right_arm_action {right_arm_action}, tau {tau}")

                if cfg.ee:
                    right_ee_action = action_np[right_arm_dof : right_arm_dof + ee_dof]
                    logger_mp.info(f"EE Action: right {right_ee_action}")

                    with ee_shared_mem["lock"]:
                        full_state = np.array(ee_shared_mem["state"][:])
                        right_ee_state = full_state[ee_dof:]

                    if isinstance(ee_shared_mem["right"], SynchronizedArray):
                        ee_shared_mem["right"][:] = to_list(right_ee_action)
                    elif hasattr(ee_shared_mem["right"], "value"):
                        ee_shared_mem["right"].value = to_scalar(right_ee_action)

                if cfg.visualization:
                    observation, current_arm_q = process_images_and_observations(
                        tv_img_array, wrist_img_array, tv_img_shape, wrist_img_shape, is_binocular, has_wrist_cam, arm_ctrl
                    )
                    state = np.concatenate((current_arm_q, right_ee_state))

                    visualization_data(idx, observation, state, action_np, rerun_logger)

                # Maintain frequency
                time.sleep(max(0, (1.0 / cfg.frequency) - (time.perf_counter() - loop_start_time)))

    finally:
        try:
            arm_ctrl.ctrl_dual_arm_go_home()
        except Exception as e:
            logger_mp.error(f"Failed to go home: {e}")
        cleanup_resources(image_info)


if __name__ == "__main__":
    replay_main()
