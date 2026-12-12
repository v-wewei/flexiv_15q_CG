"""Flexiv model loaded through the native Genesis URDF parser."""

from dataclasses import fields
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import genesis as gs
import numpy as np
import trimesh

from towel_task import FINGERS, SIDES
from genesis.engine.entities.rigid_entity.description import RigidEntityDescription
from genesis.utils.urdf import parse_urdf
from scipy.spatial.transform import Rotation

MODEL_DIR = Path(__file__).resolve().parent / "robot_model"
POSES = json.loads((MODEL_DIR / "towel_poses.json").read_text())


class FlexivDescription(RigidEntityDescription):
    """Use only the Genesis URDF pass, with the fixed fixture as the root."""

    def _parse_scene(self, morph, resolution):
        links, joints, geoms, equalities = parse_urdf(morph, self.surface)
        for link, group in zip(links, joints):
            parent = link["parent_idx"]
            link["path"] = (*(links[parent]["path"] if parent >= 0 else ()), link["name"])
            link["root_idx"] = 0
            link["is_robot"] = np.array(True)
            group[:] = [j for j in group if j["n_dofs"]]
            for joint in group:
                name = joint["name"]
                # IPC places collision meshes at zero on build. Measure all
                # joint coordinates from the task's symmetric ready posture.
                angle = POSES[name]["ready"]
                rest = Rotation.from_quat(link["quat"], scalar_first=True)
                turn = Rotation.from_rotvec(joint["dofs_motion_ang"][0] * angle)
                link["quat"] = (rest * turn).as_quat(scalar_first=True)
                joint["dofs_limit"] -= angle
                if not name.endswith("_4"):
                    joint["dofs_armature"][:] = 0.035 if "_joint_" not in name else 0.0003
            if link["name"] == "left_base_link":
                link["contact_exclusions"] = [f"left_{finger}_link_2" for finger in ("index", "middle", "ring", "little")]
        return links, joints, geoms, equalities


def robot_description(scene, material):
    root = ET.parse(MODEL_DIR / "dual_flexiv_pantheon.urdf").getroot()
    for mesh in root.iter("mesh"):
        mesh.set("filename", str(MODEL_DIR / mesh.get("filename")))
    for joint in root.findall("joint"):
        name = joint.get("name")
        if name.endswith("_joint_4"):
            ET.SubElement(joint, "mimic", joint=name[:-1] + "3", multiplier="1", offset="0")
    morph = gs.morphs.URDF(file=ET.tostring(root, encoding="unicode"), fixed=True,
                           merge_fixed_links=False, default_armature=None)
    spec = gs.entities.Rigid(morph=morph, material=material, name="flexiv",
                             vis=gs.options.EntityVisOptions(debug_vis_mode="collision"))
    surface = gs.surfaces.Default(double_sided=False)
    desc = FlexivDescription.resolve(spec, surface, scene.sim.rigid_solver.options, False)
    return RigidEntityDescription(**{f.name: getattr(desc, f.name) for f in fields(desc) if f.init})


def _link_pose(link):
    pos = link.get_pos().cpu().numpy().copy()
    quat = link.get_quat().cpu().numpy()
    return pos, Rotation.from_quat(quat, scalar_first=True)


def add_table(scene):
    scene.add_entity(gs.morphs.Plane())
    for x in (0.40, 1.30):
        for y in (-0.45, 0.45):
            scene.add_entity(gs.morphs.Box(pos=(x, y, 0.335), size=(0.07, 0.07, 0.67), fixed=True),
                             surface=gs.surfaces.Plastic(color=(0.28, 0.25, 0.22, 1.0)))
    scene.add_entity(gs.morphs.Box(pos=(0.85, 0.0, 0.695), size=(1.0, 1.0, 0.05), fixed=True),
                     material=gs.materials.Rigid(coup_friction=0.6),
                     surface=gs.surfaces.Plastic(color=(0.53, 0.38, 0.26, 1.0)))


class GenesisRobot:
    """A separate rigid scene lets IK and clearance checks leave the live IPC world alone."""

    def _setup_robot(self, desc):
        self._planning_scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=self.timestep))
        add_table(self._planning_scene)
        probe = self._planning_scene.sim.add_entity(desc=desc)
        self._planning_scene.build()
        self._probe = probe
        indices = {j.name: j.dofs_idx_local[0] for j in self.robot.joints if j.n_dofs}
        if indices.keys() != POSES.keys() or any(probe.get_joint(n).dofs_idx_local != [i] for n, i in indices.items()):
            raise RuntimeError("Genesis joint layout differs from the Flexiv task")
        names = sorted(indices, key=indices.get)
        self.ready_pose, self._pregrasp, self._pinch = (
            np.array([POSES[n][key] for n in names]) for key in ("ready", "pregrasp", "pinch")
        )
        self.joint_names = tuple(n for n in POSES if not n.endswith("_joint_4"))
        self._controlled = np.array([indices[n] for n in self.joint_names])
        self._arms = np.array([[indices[f"{side}_joint{i}"] for i in range(1, 8)] for side in SIDES])
        self._fingers = [[indices[f"{side}_{finger}_joint_{i}"] for finger in FINGERS
                          for i in range(1, 5)] for side in SIDES]
        self._wrists = [self.robot.get_link(f"{side}_link7") for side in SIDES]
        self._tips = [[self.robot.get_link(f"{side}_{finger}_link_4") for finger in FINGERS[:2]]
                      for side in SIDES]
        self._distal = [trimesh.load_mesh(MODEL_DIR / f"{side}_pantheonhand/distal_col.STL") for side in SIDES]
        probe.set_qpos(self._pinch - self.ready_pose)
        self._wrist_rotations, self._local_pinch = [], []
        for hand, wrist in enumerate(self._wrists):
            pos, rot = _link_pose(probe.get_link(wrist.name))
            center = self._center(hand, [probe.get_link(tip.name) for tip in self._tips[hand]])
            self._wrist_rotations.append(rot)
            self._local_pinch.append(rot.inv().apply(center - pos))
        self._local_pinch = np.array(self._local_pinch)

    def _center(self, hand, tips):
        center = self._distal[hand].center_mass
        return np.mean([pos + rot.apply(center) for pos, rot in map(_link_pose, tips)], axis=0)

    def _tip_centers(self):
        return np.array([self._center(hand, tips) for hand, tips in enumerate(self._tips)])

    def _pinch_pose(self, hand):
        pos, rot = _link_pose(self._wrists[hand])
        return pos + rot.apply(self._local_pinch[hand]), rot.as_quat(scalar_first=True)

    def _grasp_orientation(self, hand, pitch, yaw=0):
        rotation = Rotation.from_euler("ZY", [yaw, pitch], degrees=True)
        quat = (rotation * self._wrist_rotations[hand]).as_quat(scalar_first=True)
        return quat, rotation.apply([0., 0., 0.013])

    def _grasp_anchor(self, hand, vertex, tolerance=0.010):
        point = self.towel_vertices[vertex]
        for tip in self._tips[hand]:
            pos, rot = _link_pose(tip)
            local = rot.inv().apply(point - pos)
            gap = np.linalg.norm(self._distal[hand].vertices - local, axis=1).min()
            if gap > tolerance:
                raise RuntimeError(f"{tip.name} is {gap * 1000:.1f} mm from the selected towel point")
        pos, rot = _link_pose(self._wrists[hand])
        return rot.inv().apply(point - pos)

    def _solve_pose(self, hand, target, seed, fingers, anchor=None, wrist_quat=None, *, rotation_weight=0.18):
        if anchor is None:
            anchor = self._local_pinch[hand]
        if wrist_quat is None:
            wrist_quat = self._wrist_rotations[hand].as_quat(scalar_first=True)
        arm = self._arms[hand]
        pose = fingers.copy()
        pose[arm] = seed[arm]
        q, residual = self._probe.inverse_kinematics(
            link=self._probe.get_link(self._wrists[hand].name), pos=target,
            quat=wrist_quat if rotation_weight else None, local_point=anchor,
            init_qpos=pose - self.ready_pose, dofs_idx_local=arm.tolist(),
            max_samples=1, max_solver_iters=100, max_step_size=0.18, return_error=True,
        )
        error = residual.cpu().numpy()
        if not np.isfinite(error).all() or np.linalg.norm(error[:3]) > 0.0005 or (
            rotation_weight and np.linalg.norm(error[3:]) > 0.006
        ):
            raise RuntimeError(f"{SIDES[hand].capitalize()} arm cannot reach {target.round(3)} m")
        pose[arm] = q.cpu().numpy()[arm] + self.ready_pose[arm]
        return pose

    def _check_arm_clearance(self, hand, pose):
        probe = self._probe
        probe.set_qpos(pose - self.ready_pose)
        probe.detect_collision()
        contacts = probe.solver.collider.get_contacts()
        for i in np.flatnonzero(contacts["penetration"].cpu().numpy() > 0.002):
            names = [probe.solver.links[int(contacts[key][i])].name for key in ("link_a", "link_b")]
            if any(name.startswith(SIDES[hand] + "_") for name in names):
                raise RuntimeError(f"{SIDES[hand]} arm would collide at {names[0]} / {names[1]}")
