#!/bin/bash

python unitree_lerobot/eval_robot/replay_robot.py \
    --repo_id=Losilof39/pick_cube_v4_cr \
    --root="" \
    --episodes=0 \
    --frequency=15 \
    --arm="G1_29" \
    --ee="inspire1" \
    --visualization=false \
    --motion=true \
    --network_interface=enxc8a362207b50