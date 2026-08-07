# Standard Library
import argparse
import sys

# Third Party
import torch

# CuRobo
from curobo.kinematics import Kinematics, KinematicsCfg
from curobo.types import JointState


def forward_kinematics():
    """Demonstrate forward kinematics with cuRobo.

    Returns:
        True if all checks passed.
    """
    config = KinematicsCfg.from_robot_yaml_file("/home/devi/giava/curobo/giava_curobo.yml")
    robot = Kinematics(config)
    print(robot.joint_names)

    print(f"Robot has {robot.get_dof()} degrees of freedom")
    print(f"Tool frames: {robot.tool_frames}")

    # Single FK for 3 arms
    q = torch.zeros(1, robot.get_dof(), device="cuda", dtype=torch.float32)

    state = robot.compute_kinematics(
        JointState.from_position(
            q,
            joint_names=robot.joint_names
        )
    )

    print(dir(state))

    left_pose = state.tool_poses.get_link_pose("leftgripper_base")
    right_pose = state.tool_poses.get_link_pose("rightgripper_base")
    middle_pose = state.tool_poses.get_link_pose("middlecamera_cover")

    print("\nLeft arm FK:")
    print(f"  EE position: {left_pose.position}")
    print(f"  EE quaternion (wxyz): {left_pose.quaternion}")

    print("\nRight arm FK:")
    print(f"  EE position: {right_pose.position}")
    print(f"  EE quaternion (wxyz): {right_pose.quaternion}")

    print("\nMiddle arm FK:")
    print(f"  EE position: {middle_pose.position}")
    print(f"  EE quaternion (wxyz): {middle_pose.quaternion}")

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Forward Kinematics with cuRobo")
    parser.add_argument("--test", action="store_true", help="Run as self-test with assertions")
    args = parser.parse_args()

    forward_kinematics()

if __name__ == "__main__":
    main()
