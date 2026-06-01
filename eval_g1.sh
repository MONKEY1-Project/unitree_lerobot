#!/bin/bash

python unitree_lerobot/eval_robot/eval_g1.py \
        --policy.path=unitree_lerobot/eval_robot/diffusion_policies/pick_and_place_100k_57ep/pretrained_model \
        --repo_id=Losilof39/pick_cube_v4_cr \
        --root="" \
        --episodes=0 \
        --frequency=15 \
        --arm="G1_29" \
        --ee="inspire1" \
        --visualization=false \
        --motion=true \
        --network_interface=wlp2s0 \
        --use_depth=true

# Ethernet: enxc8a362207b50
# WIFI: wlp2s0