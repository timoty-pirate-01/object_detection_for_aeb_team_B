FROM ros:humble-ros-base

RUN apt update && apt upgrade -y
RUN apt install wget -y
RUN apt install ros-humble-rmw-cyclonedds-cpp -y

WORKDIR /ws

RUN mkdir src

WORKDIR /ws/src

RUN git clone https://github.com/timoty-pirate-01/object_detection_for_aeb_team_B.git
RUN git clone https://github.com/jkk-research/crp_msgs.git
RUN git clone https://github.com/tier4/tier4_autoware_msgs.git

WORKDIR /ws

RUN wget -O onnxruntime-linux-x64-1.32.0.tgz \
"https://sourceforge.net/projects/onnx-runtime.mirror/files/v1.32.0/onnxruntime-linux-x64-1.32.0.tgz/download"

RUN tar -xzf onnxruntime-linux-x64-1.32.0.tgz

RUN rm onnxruntime-linux-x64-1.32.0.tgz
RUN mv onnxruntime-linux-x64-1.32.0 /opt/onnxruntime

RUN rosdep update
RUN rosdep install --from-paths src --ignore-src -y

RUN /bin/bash -c "source /opt/ros/humble/setup.bash && colcon build --cmake-args -DONNXRUNTIME_ROOT=/opt/onnxruntime"

CMD ["bash", "-c", "source /ws/install/setup.bash && cd /ws/src/object_detection_for_aeb_team_B/perception && ros2 launch behavior_planner braking_system.launch.py"]
