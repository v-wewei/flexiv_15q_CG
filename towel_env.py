"""Randomized towel scene with a two-stage grasp and circular lift."""

from pathlib import Path
from queue import SimpleQueue
import time
from xml.etree import ElementTree

import mujoco as mj
import numpy as np

from towel_task import (ARC_HEIGHT, DEFAULT_LIFT_TARGETS, FINGERS, SIDES, TARGET_MOVES,
                        TowelTask, run_task, task_frames)

SCENE = Path(__file__).resolve().parent / "robot_model" / "towel_scene.xml"


JOINT_NAMES = tuple(
    name
    for side in SIDES
    for name in (
        *(f"{side}_joint{i}" for i in range(1, 8)),
        *(f"{side}_{finger}_joint_{i}" for finger in FINGERS for i in range(1, 4)),
    )
)



def _filter_palm_collisions(spec):
    for finger in ("index", "middle", "ring", "little"):
        spec.add_exclude(bodyname1="left_base_link", bodyname2=f"left_{finger}_link_2")


def configure_flexiv(spec):
    """Configure the joint drives and collision filtering for the task pose."""
    for body in spec.bodies:
        if body.name.startswith(("left_", "right_")):
            body.gravcomp = 1
    for geom in spec.geoms:
        if any(f"_{name}_link_4_collision_" in geom.name for name in ("thumb", "index")):
            geom.friction[0] = 1.4
    # The URDF palm hull overlaps the adjacent proximal finger housings.
    _filter_palm_collisions(spec)

    for name in JOINT_NAMES:
        arm = name.split("_")[1].startswith("joint")
        joint = spec.joint(name)
        joint.armature = 0.035 if arm else 0.0003
        actuator = spec.add_actuator(
            name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
            ctrlrange=joint.range, ctrllimited=1,
        )
        actuator.set_to_position(kp=500 if arm else 5, kv=38 if arm else 0.10)
    for side in SIDES:
        for finger in FINGERS:
            last = f"{side}_{finger}_joint_4"
            spec.add_equality(
                name=f"{last}_coupling", type=mj.mjtEq.mjEQ_JOINT,
                name1=last, name2=f"{side}_{finger}_joint_3",
                objtype=mj.mjtObj.mjOBJ_JOINT, data=[0, 1] + [0] * 10,
                solref=[0.008, 1],
            )


def rigid_flexiv_model():
    """Compile the robot and table alone for kinematics and clearance checks."""
    scene = ElementTree.parse(SCENE).getroot()
    scene.find("include").set("file", str(SCENE.with_name("dual_flexiv_handq15.xml")))
    scene.find("option").set("integrator", "implicitfast")
    world = scene.find("worldbody")
    world.remove(world.find("include"))
    ElementTree.SubElement(scene, "compiler", meshdir=str(SCENE.parent))
    spec = mj.MjSpec.from_string(ElementTree.tostring(scene, encoding="unicode"))
    _filter_palm_collisions(spec)
    return spec.compile()


class FlexivKinematics:
    """Task geometry and IK using an independent MuJoCo data buffer."""

    def _setup_kinematics(self):
        self.joint_names = JOINT_NAMES
        self._ik_data = mj.MjData(self.model)
        self._controlled = np.array([self.model.joint(name).qposadr[0] for name in self.joint_names])
        self._wrist_ids = [self.model.body(f"{side}_link7").id for side in SIDES]
        self._arm_joints = np.array([[self.model.joint(f"{side}_joint{i}").id for i in range(1, 8)] for side in SIDES])
        self._arms = self.model.jnt_qposadr[self._arm_joints]
        self._fingers = [
            [self.model.joint(f"{side}_{finger}_joint_{joint}").qposadr[0]
             for finger in FINGERS for joint in range(1, 5)]
            for side in SIDES
        ]
        self._tips = np.array([[self.model.geom(f"{side}_{finger}_link_4_collision_0").id
                                for finger in ("thumb", "index")] for side in SIDES])

        self.ready_pose = self.model.key("towel_ready").qpos.copy()
        self._pregrasp = self.model.key("towel_pregrasp").qpos.copy()
        open_pose = self.model.key("arms_start_hands_open").qpos
        pinch_pose = self.model.key("arms_start_hands_pinch").qpos
        self._pinch = self._pregrasp.copy()
        for side in SIDES:
            closure = 0.95 if side == "left" else 0.90
            for finger in ("thumb", "index"):
                for joint in range(1, 5):
                    index = self.model.joint(f"{side}_{finger}_joint_{joint}").qposadr[0]
                    self._pinch[index] = open_pose[index] + closure * (pinch_pose[index] - open_pose[index])

        self._ik_data.qpos[:] = self._pinch
        mj.mj_kinematics(self.model, self._ik_data)
        centers = self._ik_data.geom_xpos[self._tips].mean(axis=1)
        self._wrist_quats = self._ik_data.xquat[self._wrist_ids].copy()
        rotations = self._ik_data.xmat[self._wrist_ids].reshape(2, 3, 3)
        self._local_pinch = np.einsum("nji,nj->ni", rotations, centers - self._ik_data.xpos[self._wrist_ids])

    def _solve_pose(self, hand, target, seed, fingers, anchor=None, wrist_quat=None,
                    *, rotation_weight=0.18):
        model, probe = self.model, self._ik_data
        probe.qpos[:] = fingers
        wrist, arm, joint_ids = self._wrist_ids[hand], self._arms[hand], self._arm_joints[hand]
        near = seed[arm]
        angles = near.copy()
        dofs = model.jnt_dofadr[joint_ids]
        lower, upper = model.jnt_range[joint_ids].T
        jac_pos = np.empty((3, model.nv))
        jac_rot = np.empty_like(jac_pos)
        rotation_error = np.empty(3)
        if anchor is None:
            anchor = self._local_pinch[hand]
        if wrist_quat is None:
            wrist_quat = self._wrist_quats[hand]
        for _ in range(100):
            probe.qpos[arm] = angles
            mj.mj_kinematics(model, probe)
            mj.mj_comPos(model, probe)
            rotation = probe.xmat[wrist].reshape(3, 3)
            center = probe.xpos[wrist] + rotation @ anchor
            position_error = target - center
            mj.mju_subQuat(rotation_error, wrist_quat, probe.xquat[wrist])
            if np.linalg.norm(position_error) < 0.0005 and (
                rotation_weight == 0 or np.linalg.norm(rotation_error) < 0.006
            ):
                return probe.qpos.copy()
            mj.mj_jac(model, probe, jac_pos, jac_rot, center, wrist)
            jacobian = np.vstack((jac_pos[:, dofs], rotation_weight * jac_rot[:, dofs]))
            error = np.r_[position_error, rotation_weight * (rotation @ rotation_error)]
            delta = np.linalg.solve(jacobian.T @ jacobian + np.eye(7) * 0.0003,
                                    jacobian.T @ error + 0.00005 * (near - angles))
            angles = np.clip(angles + np.clip(delta, -0.18, 0.18), lower + 0.004, upper - 0.004)
        raise RuntimeError(f"{SIDES[hand].capitalize()} arm cannot reach {target.round(3)} m")

    def _grasp_anchor(self, hand, vertex, tolerance=0.010):
        point = self.towel_vertices[vertex]
        for finger, geom in zip(("thumb", "index"), self._tips[hand]):
            mesh = self.model.geom_dataid[geom]
            first = self.model.mesh_vertadr[mesh]
            surface = self.model.mesh_vert[first:first + self.model.mesh_vertnum[mesh]]
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            local = rotation.T @ (point - self.data.geom_xpos[geom])
            gap = np.linalg.norm(surface - local, axis=1).min()
            if gap > tolerance:
                raise RuntimeError(f"{SIDES[hand]} {finger} is {gap * 1000:.1f} mm from the selected towel point")

        wrist = self._wrist_ids[hand]
        rotation = self.data.xmat[wrist].reshape(3, 3)
        return rotation.T @ (point - self.data.xpos[wrist])

    def _check_arm_clearance(self, hand, pose):
        probe = self._ik_data
        probe.qpos[:] = pose
        mj.mj_fwdPosition(self.model, probe)
        prefix = SIDES[hand] + "_"
        for contact in probe.contact[:probe.ncon]:
            if min(contact.geom) < 0 or contact.dist >= -0.002:
                continue
            names = [self.model.geom(int(geom)).name for geom in contact.geom]
            if any(name.startswith(prefix) for name in names):
                raise RuntimeError(f"{SIDES[hand].capitalize()} arm would collide at {names[0]} / {names[1]}")

    def _tip_centers(self):
        return self.data.geom_xpos[self._tips].mean(axis=1)

    def _pinch_pose(self, hand):
        wrist = self._wrist_ids[hand]
        center = self.data.xpos[wrist] + self.data.xmat[wrist].reshape(3, 3) @ self._local_pinch[hand]
        return center, self.data.xquat[wrist].copy()

    def _grasp_orientation(self, hand, pitch, yaw=0):
        turn, tilt, grasp_quat = np.empty(4), np.empty(4), np.empty(4)
        mj.mju_axisAngle2Quat(turn, np.array([0., 0., 1.]), np.deg2rad(yaw))
        mj.mju_axisAngle2Quat(tilt, np.array([0., 1., 0.]), np.deg2rad(pitch))
        rotation = np.empty(4)
        mj.mju_mulQuat(rotation, turn, tilt)
        mj.mju_mulQuat(grasp_quat, rotation, self._wrist_quats[hand])
        tip_offset = np.empty(3)
        mj.mju_rotVecQuat(tip_offset, np.array([0., 0., 0.013]), rotation)
        return grasp_quat, tip_offset


class TowelEnv(FlexivKinematics, TowelTask):
    """Simulate towel manipulation with joint position commands in radians."""

    engine_name = f"MuJoCo {mj.__version__}"

    def __init__(self, *, fine=False):
        includes = None
        if fine:
            cloth_file = SCENE.with_name("towel_cloth.xml")
            cloth = ElementTree.parse(cloth_file).getroot()
            grid = cloth.find("flexcomp")
            grid.set("count", "15 31 1")
            grid.set("spacing", "0.025 0.025 0.025")
            includes = {cloth_file.name: ElementTree.tostring(cloth)}
        spec = mj.MjSpec.from_file(str(SCENE), include=includes)
        configure_flexiv(spec)
        for side in SIDES:
            spec.add_equality(
                name=f"{side}_grasp", type=mj.mjtEq.mjEQ_CONNECT,
                name1=f"{side}_link7", name2="towel_0", objtype=mj.mjtObj.mjOBJ_BODY,
                active=0, solref=[0.006, 1], solimp=[0.98, 0.999, 0.001, 0.5, 2],
            )

        self.model = spec.compile()
        self.arc_goal = None
        self.arc_error = None
        self.top_lift_error = None
        self.transfer_goal = None
        self.frame_steps = round(0.016 / self.model.opt.timestep)
        self.data = mj.MjData(self.model)
        flex = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, "towel")
        first = self.model.flex_vertadr[flex]
        self._vertices = slice(first, first + self.model.flex_vertnum[flex])
        self._towel_bodies = self.model.flex_vertbodyid[self._vertices]
        self._towel_qpos = self.model.jnt_qposadr[self.model.body_jntadr[self._towel_bodies]][:, None] + np.arange(3)
        self._rest_vertices = self.model.body_pos[self._towel_bodies].copy()
        self._table_z = float(self.model.geom("tabletop").pos[2] + self.model.geom("tabletop").size[2])
        self._table_xy = self.model.geom("tabletop").pos[:2]
        self.timestep = self.model.opt.timestep
        self._grip_ids = [self.model.equality(f"{side}_grasp").id for side in SIDES]
        self._setup_kinematics()

    @property
    def towel_vertices(self):
        """Return current towel vertex positions in world coordinates (meters)."""
        return self.data.flexvert_xpos[self._vertices].copy()

    def _spawn_towel(self, spawn):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.ready_pose
        self.data.qpos[self._towel_qpos] = spawn - self._rest_vertices

    def step(self, targets, steps=1):
        """Advance physics toward 44 joint targets in the order of joint_names."""
        targets = np.asarray(targets, dtype=float)
        if targets.shape != self.data.ctrl.shape or not np.isfinite(targets).all():
            raise ValueError(f"Expected {self.model.nu} finite joint targets in radians")
        self.data.ctrl[:] = targets
        mj.mj_step(self.model, self.data, nstep=steps)
        mj.mj_forward(self.model, self.data)

    def _attach(self, hand, vertex, anchor):
        eq = self._grip_ids[hand]
        self.model.eq_obj2id[eq] = self._towel_bodies[vertex]
        self.model.eq_data[eq, :3] = anchor
        self.model.eq_data[eq, 3:6] = 0
        self.data.eq_active[eq] = True

    def _step_with_drag(self, targets):
        bodies = self._towel_bodies
        forces = self.data.xfrc_applied[bodies, :3].copy()
        drag = 7 * self.model.body_mass[bodies, None] * self.data.qvel[self._towel_qpos]
        try:
            self.data.xfrc_applied[bodies, :3] = forces - drag
            self.step(targets, steps=self.frame_steps)
        finally:
            self.data.xfrc_applied[bodies, :3] = forces

    def _check_arm_clearance(self, hand, pose):
        pose = pose.copy()
        pose[self._towel_qpos] = self.data.qpos[self._towel_qpos]
        super()._check_arm_clearance(hand, pose)

    @property
    def qpos(self):
        return self.data.qpos

    @property
    def ctrl(self):
        return self.data.ctrl

    @property
    def time(self):
        return self.data.time

    def _reset_clock(self):
        self.data.time = 0.0

    @property
    def gripping(self):
        return self.data.eq_active[self._grip_ids]

    def _release(self, hand):
        self.data.eq_active[self._grip_ids[hand]] = False

    def _check_warnings(self):
        if any(warning.number for warning in self.data.warning):
            raise RuntimeError("MuJoCo reported a simulation warning")


def _show(env, args, lift_targets):
    from glfw import KEY_F8, KEY_F9
    from mujoco import viewer

    commands = SimpleQueue()

    def on_key(key):
        if key in (KEY_F8, KEY_F9):
            commands.put("F8" if key == KEY_F8 else "F9")
        elif 0 <= key <= 127 and (chr(key) in TARGET_MOVES or chr(key) in "GRN"):
            commands.put(chr(key))

    with viewer.launch_passive(env.model, env.data, key_callback=on_key) as window:
        window.cam.lookat[:] = (0.65, 0, 0.90)
        window.cam.distance = 2.6
        window.cam.azimuth = 135
        window.cam.elevation = -28
        markers = [window.user_scn.geoms[i] for i in range(2)]
        colors = np.array([[0.08, 0.85, 0.65, 0.9], [0.25, 0.58, 1.0, 0.9]], dtype=np.float32)
        for i, marker in enumerate(markers):
            mj.mjv_initGeom(marker, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.019), lift_targets[i],
                            np.eye(3).ravel(), colors[i])
            marker.label = f"{SIDES[i].capitalize()} lift"
        window.user_scn.ngeom = len(markers)

        def move_marker(hand, pos):
            markers[hand].pos[:] = pos

        frames = task_frames(env, args, lift_targets, commands, move_marker)
        while window.is_running():
            frame_start = time.monotonic()
            with window.lock():
                next(frames)
            window.sync()
            time.sleep(max(0.0, env.frame_steps * env.model.opt.timestep - (time.monotonic() - frame_start)))


def main():
    run_task(lambda fine, show_viewer: TowelEnv(fine=fine), _show)


if __name__ == "__main__":
    main()
