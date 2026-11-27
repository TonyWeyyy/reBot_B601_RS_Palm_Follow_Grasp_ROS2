from glob import glob
import os
from setuptools import find_packages, setup

package_name = "rebot_palm_follow_grasp"


def _glob_files(pattern):
    return [p for p in glob(pattern) if os.path.isfile(p)]


setup(
    name=package_name,
    version="3.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), _glob_files("config/*.yaml")),
        (os.path.join("share", package_name, "config"), _glob_files("config/*.json")),
        (os.path.join("share", package_name, "config"), _glob_files("config/*.task")),
        (os.path.join("share", package_name, "launch"), _glob_files("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="rebot",
    maintainer_email="tony@localhost.localdomain",
    description="reBot Arm B601-RS + Gemini 305 v14 visual servoing & v15 MuJoCo teleop (ROS2 Humble)",
    license="MIT",
    entry_points={
        "console_scripts": [
            "vision_node = rebot_palm_follow_grasp.vision_node:main",
            "servo_node = rebot_palm_follow_grasp.servo_node:main",
            "mujoco_bridge_node = rebot_palm_follow_grasp.mujoco_bridge_node:main",
        ],
    },
)
