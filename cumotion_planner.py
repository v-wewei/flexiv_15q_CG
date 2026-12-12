"""Collision-aware free-space path planning for one Flexiv arm at a time."""

import json
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
import subprocess

import mujoco as mj
import numpy as np

from towel_task import SIDES


PROJECT = Path(__file__).resolve().parent
IMAGE = "flexiv-cumotion:2.0.0"


class CumotionPlanner:
    def __init__(self, model, ready_pose):
        self.model = model
        self.data = mj.MjData(model)
        self.commands = subprocess.Popen(
            ["docker", "run", "--rm", "--interactive", "--gpus", "all", "--network", "none",
             "--volume", f"{PROJECT / 'cumotion_worker.py'}:/planner/cumotion_worker.py:ro",
             "--volume", f"{PROJECT / 'robot_model'}:/robot_model:ro", IMAGE],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            meshes, boxes, ignore = self._geometry()
            joints = {model.joint(i).name: ready_pose[model.jnt_qposadr[i]] for i in range(model.njnt)}
            ready = self._request(op="initialize", meshes=meshes, boxes=boxes, joints=joints, ignore=ignore)
            self.spheres = [
                [(model.body(body).id, np.asarray(center)) for body, center, _ in ready["spheres"][side]]
                for side in SIDES
            ]
            self.indices = [
                np.array([model.joint(name).qposadr[0] for name in ready["joints"][side]])
                for side in SIDES
            ]
        except BaseException:
            self.close()
            raise

    def _geometry(self):
        meshes, boxes = [], []
        depth = {side: {} for side in SIDES}
        for i in range(self.model.ngeom):
            geom = self.model.geom(i)
            if not (geom.contype[0] or geom.conaffinity[0]):
                continue
            body = self.model.body(int(geom.bodyid[0]))
            side = body.name.split("_", 1)[0]
            if geom.type[0] == mj.mjtGeom.mjGEOM_BOX and side not in SIDES:
                boxes.append((geom.pos.tolist(), (2 * geom.size).tolist()))
            if geom.type[0] != mj.mjtGeom.mjGEOM_MESH or side not in SIDES:
                continue
            suffix = body.name.removeprefix(f"{side}_")
            if suffix == "base_link" or suffix.startswith("adapter_"):
                part = 7
            elif suffix in {f"link{j}" for j in range(1, 8)}:
                part = int(suffix[4:])
            else:
                # The full-path MuJoCo check uses the articulated finger meshes.
                continue
            mesh = int(geom.dataid[0])
            first, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
            vertices = self.model.mesh_vert[first:first + count]
            first, count = self.model.mesh_faceadr[mesh], self.model.mesh_facenum[mesh]
            faces = self.model.mesh_face[first:first + count]
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, geom.quat)
            local = vertices @ rotation.reshape(3, 3).T + geom.pos
            meshes.append((side, body.name, local.tolist(), faces.tolist(), 4 if part < 7 else 3))
            depth[side][body.name] = part
        ignore = {
            side: {
                name: [other for other, other_part in parts.items()
                       if name < other and abs(part - other_part) <= 1]
                for name, part in parts.items()
            }
            for side, parts in depth.items()
        }
        boxes.append(([0.0, 0.0, -0.05], [6.0, 6.0, 0.10]))
        return meshes, boxes, ignore

    def _request(self, **message):
        if self.commands.stdin.closed:
            raise RuntimeError("The cuMotion worker has stopped. Restart the simulator to reconnect.")
        try:
            self.commands.stdin.write(json.dumps(message) + "\n")
            self.commands.stdin.flush()
            with DefaultSelector() as poll:
                poll.register(self.commands.stdout, EVENT_READ)
                if not poll.select(timeout=60):
                    self.close()
                    raise RuntimeError("cuMotion timed out")
            response = self.commands.stdout.readline()
        except BrokenPipeError as error:
            self.close()
            raise RuntimeError("cuMotion stopped. Check Docker and run ./setup_cumotion.sh") from error
        if not response:
            self.close()
            raise RuntimeError("cuMotion stopped. Check Docker and run ./setup_cumotion.sh")
        result = json.loads(response)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def plan(self, hand, start, goal, *, obstacle_pose=None):
        self.data.qpos[:] = start if obstacle_pose is None else obstacle_pose
        mj.mj_kinematics(self.model, self.data)
        passive_centers = [
            (self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ center).tolist()
            for body, center in self.spheres[1 - hand]
        ]
        indices = self.indices[hand]
        result = self._request(
            op="plan", side=SIDES[hand], start=start[indices].tolist(),
            goal=goal[indices].tolist(), passive_centers=passive_centers,
        )
        path = np.asarray(result["path"])
        if (path.ndim != 2 or path.shape[1] != len(indices) or len(path) < 2
                or not np.isfinite(path).all() or not np.allclose(path[0], start[indices], atol=1e-5)
                or not np.allclose(path[-1], goal[indices], atol=1e-5)):
            raise RuntimeError("cuMotion returned an invalid path")
        poses = np.linspace(start, goal, len(path))
        poses[:, indices] = path
        poses[-1] = goal
        return poses

    def close(self):
        if self.commands.stdin.closed:
            return
        try:
            self.commands.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.commands.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.commands.terminate()
            try:
                self.commands.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.commands.kill()
                self.commands.wait()
        self.commands.stdout.close()
