#!/bin/bash

IMAGE_NAME="ghcr.io/timoty-pirate-01/object_detection_for_aeb_team_b:sha-7d99004"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

docker pull "$IMAGE_NAME"

exec docker run --rm -it --network host --ipc host -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp "$IMAGE_NAME" "$@"
