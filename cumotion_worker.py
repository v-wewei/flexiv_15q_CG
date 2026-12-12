"""Run cuMotion in a separate process and exchange plans over standard input."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cumotion
import numpy as np


SIDES = ("left", "right")
URDF = "/robot_model/dual_flexiv_pantheon.urdf"


def make_spheres(meshes):
    spheres = {side: [] for side in SIDES}
    for side, body, vertices, faces, count in meshes:
        generator = cumotion.create_collision_sphere_generator(vertices, faces)
        for sphere in generator.generate_spheres(count, 0.0):
            spheres[side].append((body, np.asarray(sphere.center).tolist(), float(sphere.radius)))
    return spheres


def add_obstacle(world, kind, attribute, value, center):
    obstacle = cumotion.create_obstacle(kind)
    obstacle.set_attribute(attribute, value)
    return world.add_obstacle(obstacle, cumotion.Pose3.from_translation(center))


class ArmPlanner:
    def __init__(self, side, spheres, boxes, joints, ignore_pairs):
        joints_for_arm = [f"{side}_joint{i}" for i in range(1, 8)]
        geometry = {}
        for body, center, radius in spheres[side]:
            geometry.setdefault(body, []).append({"center": center, "radius": radius})
        xrdf = {
            "format": "xrdf",
            "format_version": 2.0,
            "default_joint_positions": joints,
            "cspace": {
                "joint_names": joints_for_arm,
                "acceleration_limits": [5.0] * 7,
                "jerk_limits": [50.0] * 7,
            },
            "tool_frames": [f"{side}_link7"],
            "world_collision": {"geometry": "flexiv"},
            "self_collision": {"geometry": "flexiv", "ignore": ignore_pairs[side]},
            "geometry": {"flexiv": {"spheres": geometry}},
        }
        with TemporaryDirectory() as directory:
            config_path = Path(directory) / "flexiv.xrdf"
            config_path.write_text(json.dumps(xrdf))
            self.robot = cumotion.load_robot_from_file(str(config_path), URDF)
        self.joint_names = [
            self.robot.cspace_coord_name(i) for i in range(self.robot.num_cspace_coords())
        ]

        self.world = cumotion.create_world()
        kind, attr = cumotion.Obstacle.Type, cumotion.Obstacle.Attribute
        for center, size in boxes:
            add_obstacle(self.world, kind.CUBOID, attr.SIDE_LENGTHS, np.asarray(size), np.asarray(center))
        other = SIDES[1 - SIDES.index(side)]
        self.passive_spheres = [
            add_obstacle(self.world, kind.SPHERE, attr.RADIUS, radius, np.asarray(center))
            for _, center, radius in spheres[other]
        ]
        self.view = self.world.add_world_view()
        config = cumotion.create_default_path_planner_config(self.robot, self.view)
        if not config.set_param("random_seed", 0) or not config.set_param("max_iterations", 50):
            raise RuntimeError("Could not configure the cuMotion planner")
        self.planner = cumotion.create_path_planner(config)

    def plan(self, start, goal, passive_centers):
        if len(passive_centers) != len(self.passive_spheres):
            raise ValueError("Incorrect number of passive-arm obstacle poses")
        for handle, center in zip(self.passive_spheres, passive_centers):
            self.world.set_pose(handle, cumotion.Pose3.from_translation(np.asarray(center)))
        self.view.update()
        result = self.planner.plan_to_cspace_targets(np.asarray(start), [np.asarray(goal)])
        if not result.path_found():
            raise RuntimeError("cuMotion could not find a collision-free arm path")
        return np.asarray(result.solution(0).path()).reshape(-1, len(self.joint_names)).tolist()


def serve():
    # Keep the reply stream separate from native library logging.
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    planners = {}
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request["op"] == "initialize":
                spheres = make_spheres(request["meshes"])
                planners = {
                    side: ArmPlanner(side, spheres, request["boxes"], request["joints"], request["ignore"])
                    for side in SIDES
                }
                reply = {"spheres": spheres, "joints": {side: p.joint_names for side, p in planners.items()}}
            elif request["op"] == "plan":
                planner = planners[request["side"]]
                reply = {"path": planner.plan(request["start"], request["goal"], request["passive_centers"])}
            else:
                raise ValueError("Unknown cuMotion request")
        except Exception as error:
            reply = {"error": str(error)}
        print(json.dumps(reply), file=replies, flush=True)


if __name__ == "__main__":
    serve()
