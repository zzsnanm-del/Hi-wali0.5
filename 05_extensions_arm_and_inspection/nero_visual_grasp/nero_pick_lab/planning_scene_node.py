#!/usr/bin/env python3
"""Import the stationary MuJoCo scene into MoveIt.

Simulation ground truth is used for collision geometry only.
No robot motion is requested.
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import rclpy

from geometry_msgs.msg import Pose
from shape_msgs.msg import SolidPrimitive
from moveit_msgs.msg import (
    AttachedCollisionObject,
    CollisionObject,
    ObjectColor,
    PlanningSceneComponents,
)
from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetPlanningScene,
    GetStateValidity,
)
from std_srvs.srv import Trigger

from dds_transport import configure_local_rgbd


ROOT = Path(__file__).resolve().parent
FRAME = "base_link"


def world_to_base_pose(xyz, q):

    x, y, z = xyz
    qx, qy, qz, qw = q

    norm = math.sqrt(
        qx*qx + qy*qy + qz*qz + qw*qw
    )

    if norm < 1e-9:
        raise ValueError("Invalid object quaternion")

    pose = Pose()

    # world -> base_link: rotation around Z by pi.
    pose.position.x = float(-x)
    pose.position.y = float(-y)
    pose.position.z = float(z)

    pose.orientation.x = float(-qy / norm)
    pose.orientation.y = float(qx / norm)
    pose.orientation.z = float(qw / norm)
    pose.orientation.w = float(-qz / norm)

    return pose


def make_box(name, xyz, dimensions, q):

    obj = CollisionObject()
    obj.header.frame_id = FRAME
    obj.id = name
    obj.operation = CollisionObject.ADD

    obj.pose = world_to_base_pose(xyz, q)

    box = SolidPrimitive()
    box.type = SolidPrimitive.BOX
    box.dimensions = [float(v) for v in dimensions]

    local_pose = Pose()
    local_pose.orientation.w = 1.0

    obj.primitives = [box]
    obj.primitive_poses = [local_pose]

    return obj


def make_color(name, rgb):

    result = ObjectColor()
    result.id = name

    result.color.r = float(rgb[0])
    result.color.g = float(rgb[1])
    result.color.b = float(rgb[2])
    result.color.a = 1.0

    return result


def call(node, client, request):

    if not client.wait_for_service(timeout_sec=10):
        raise RuntimeError("Service unavailable")

    future = client.call_async(request)

    rclpy.spin_until_future_complete(
        node, future, timeout_sec=10
    )

    if not future.done():
        raise RuntimeError("Service timeout")

    return future.result()


def run(node, *, baseline_acm=None):

    cfg = json.loads(
        (ROOT / "config.json").read_text()
    )

    status_client = node.create_client(
        Trigger, "/nero_lab/control/status"
    )

    response = call(
        node, status_client, Trigger.Request()
    )

    if not response.success:
        raise RuntimeError(response.message)

    status = json.loads(response.message)

    if status["state"] != "IDLE":
        raise RuntimeError("MuJoCo must be IDLE")

    scene_client = node.create_client(
        GetPlanningScene, "/get_planning_scene"
    )

    req = GetPlanningScene.Request()
    req.components.components = (
        PlanningSceneComponents.ROBOT_STATE
        | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
    )

    current = call(node, scene_client, req).scene
    js = current.robot_state.joint_state

    mapping = dict(zip(js.name, js.position))

    # Verify that MoveIt is using the actual MuJoCo state.
    for i, actual in enumerate(status["joints_rad"], 1):
        name = f"joint{i}"
        if abs(mapping[name] - actual) > 0.003:
            raise RuntimeError(f"Joint mismatch: {name}")

    f1, f2 = status["gripper_joint_positions_m"]

    if abs(mapping["gripper"] - (f1 - f2)) > 0.002:
        raise RuntimeError("Gripper state mismatch")

    print("Robot state synchronization: PASS")

    objects = []
    colors = []

    xml = ET.parse(ROOT / "scene.xml").getroot()

    static_colors = {
        "workbench": [0.20, 0.26, 0.31],
        "obstacle": [0.92, 0.55, 0.10],
    }

    for name in ("workbench", "obstacle"):

        geom = xml.find(
            f"./worldbody/geom[@name='{name}']"
        )

        if geom is None or geom.get("type") != "box":
            raise RuntimeError(f"Missing box: {name}")

        if any(k in geom.attrib for k in (
            "quat", "euler", "axisangle",
            "xyaxes", "zaxis", "fromto"
        )):
            raise RuntimeError(
                f"Unexpected static box rotation: {name}"
            )

        xyz = list(map(float, geom.get("pos").split()))

        dimensions = [
            2 * float(v)
            for v in geom.get("size").split()
        ]

        objects.append(
            make_box(
                name, xyz, dimensions, [0, 0, 0, 1]
            )
        )

        colors.append(
            make_color(name, static_colors[name])
        )

    for color, target in cfg["targets"].items():

        name = f"cube_{color}"
        xyz = status["objects"][color]["xyz_m"]
        q = status["object_quaternion_xyzw"][color]

        dimensions = [cfg["cube_edge_m"]] * 3

        objects.append(
            make_box(name, xyz, dimensions, q)
        )

        colors.append(
            make_color(name, target["color"])
        )

    print("\n===== Collision objects =====")

    for obj in objects:

        p = obj.pose.position

        print(
            obj.id,
            "base XYZ:",
            [round(p.x, 5), round(p.y, 5), round(p.z, 5)],
            "size:",
            list(obj.primitives[0].dimensions)
        )

    apply_client = node.create_client(
        ApplyPlanningScene, "/apply_planning_scene"
    )

    req = ApplyPlanningScene.Request()

    req.scene.is_diff = True
    req.scene.robot_state.is_diff = True
    req.scene.world.collision_objects = objects
    req.scene.object_colors = colors
    if baseline_acm is not None:
        req.scene.allowed_collision_matrix = baseline_acm
        managed = {f"cube_{color}" for color in cfg["targets"]}
        for attached in current.robot_state.attached_collision_objects:
            if attached.object.id not in managed:
                raise RuntimeError(f"Unexpected attached object: {attached.object.id}")
            removal = AttachedCollisionObject(link_name=attached.link_name)
            removal.object.id = attached.object.id
            removal.object.operation = CollisionObject.REMOVE
            req.scene.robot_state.attached_collision_objects.append(removal)

    result = call(node, apply_client, req)

    if not result.success:
        raise RuntimeError("ApplyPlanningScene failed")

    req = GetPlanningScene.Request()

    req.components.components = (
        PlanningSceneComponents.ROBOT_STATE
        | PlanningSceneComponents.WORLD_OBJECT_GEOMETRY
        | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS
        | PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
    )

    current = call(node, scene_client, req).scene

    ids = {
        obj.id
        for obj in current.world.collision_objects
    }

    expected = {obj.id for obj in objects}

    print("\nMoveIt collision objects:", sorted(ids))

    if not expected.issubset(ids):
        raise RuntimeError("Collision objects missing")

    if baseline_acm is not None:
        if current.robot_state.attached_collision_objects:
            raise RuntimeError("Attached objects remain after synchronization")
        if current.allowed_collision_matrix != baseline_acm:
            raise RuntimeError("Allowed Collision Matrix was not restored")
        actual_objects = {obj.id: obj for obj in current.world.collision_objects}
        for expected_object in objects:
            pose = actual_objects[expected_object.id].pose
            expected_pose = expected_object.pose
            if math.dist((pose.position.x, pose.position.y, pose.position.z),
                         (expected_pose.position.x, expected_pose.position.y,
                          expected_pose.position.z)) > .002:
                raise RuntimeError(f"Collision object position mismatch: {expected_object.id}")
    print("Planning Scene synchronization: PASS")

    # Check current robot configuration for collisions.
    validity_client = node.create_client(
        GetStateValidity, "/check_state_validity"
    )

    req = GetStateValidity.Request()
    req.robot_state = current.robot_state

    # Empty group name: check the whole robot.
    req.group_name = ""

    result = call(node, validity_client, req)

    print("\n===== Current state validity =====")
    print("valid:", result.valid)

    for contact in result.contacts:
        print(
            "Collision:",
            contact.contact_body_1,
            "<->",
            contact.contact_body_2
        )

    if not result.valid:
        raise RuntimeError(
            "Current robot state is invalid. Do not execute."
        )

    print("\nPASS: Planning Scene loaded")
    print("No robot motion executed")


def main():

    configure_local_rgbd()
    rclpy.init()

    node = rclpy.create_node("nero_planning_scene_sync")

    try:
        run(node)
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
