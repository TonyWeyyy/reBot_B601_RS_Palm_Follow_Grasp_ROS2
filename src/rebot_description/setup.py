from glob import glob
import os
from setuptools import find_packages, setup

package_name = "rebot_description"


def _glob_files(pattern):
    return [p for p in glob(pattern) if os.path.isfile(p)]


setup(
    name=package_name,
    version="2.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "urdf"), _glob_files("urdf/*")),
        (os.path.join("share", package_name, "meshes", "shared"), _glob_files("meshes/shared/*")),
        (os.path.join("share", package_name, "meshes", "visual"), _glob_files("meshes/visual/*")),
        (
            os.path.join("share", package_name, "meshes", "mujoco_collision"),
            _glob_files("meshes/mujoco_collision/*"),
        ),
        (os.path.join("share", package_name, "cad"), _glob_files("cad/*")),
        (os.path.join("share", package_name, "rviz"), _glob_files("rviz/*")),
        (os.path.join("share", package_name, "launch"), _glob_files("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="rebot",
    maintainer_email="tony@localhost.localdomain",
    description="Modular URDF/mesh description package for reBot Arm B601-RS",
    license="MIT",
    entry_points={
        "console_scripts": [
            "compose_urdf = rebot_description.urdf_builder:cli_main",
            "default_joint_state_pub = rebot_description.default_joint_state_pub:main",
        ],
    },
)
