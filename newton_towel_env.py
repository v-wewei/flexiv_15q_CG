"""Flexiv towel manipulation with Newton's rigid-body and Style3D solvers."""

from contextlib import ExitStack
from operator import index
from queue import SimpleQueue
from time import monotonic, sleep

import mujoco as mj
import newton
from newton.solvers import SolverMuJoCo, SolverStyle3D, style3d
import numpy as np
import warp as wp

from towel_env import SCENE, FlexivKinematics, rigid_flexiv_model
from towel_task import FINGERS, SIDES, TowelTask, run_task, task_frames


def towel_grid(fine):
    rows, cols = (15, 31) if fine else (9, 17)
    x, y = np.meshgrid(np.linspace(-0.175, 0.175, rows), np.linspace(-0.375, 0.375, cols), indexing="ij")
    vertices = np.column_stack((x.ravel() + 0.85, y.ravel(), np.full(x.size, 0.76)))
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1].reshape(-1, 1)
    faces = (cells + [0, cols, cols + 1, 0, cols + 1, 1]).reshape(-1, 3)
    return vertices, faces


@wp.kernel
def cloth_drag(
    velocity: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    rate: wp.array(dtype=float),
    forces: wp.array(dtype=wp.vec3),
):
    particle = wp.tid()
    forces[particle] = -rate[0] * mass[particle] * velocity[particle]


@wp.kernel
def follow_wrist(
    held: wp.array(dtype=int),
    anchors: wp.array(dtype=wp.vec3),
    wrists: wp.array(dtype=int),
    previous: wp.array(dtype=wp.transform),
    current: wp.array(dtype=wp.transform),
    dt: float,
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
):
    hand = wp.tid()
    vertex = held[hand]
    if vertex >= 0:
        wrist = wrists[hand]
        target = wp.transform_point(current[wrist], anchors[hand])
        positions[vertex] = target
        velocities[vertex] = (target - wp.transform_point(previous[wrist], anchors[hand])) / dt


class NewtonTowelEnv(FlexivKinematics, TowelTask):
    """Run the shared towel task against the Newton Style3D particle state."""

    engine_name = "Newton Style3D"
    timestep = 0.002
    frame_steps = 8

    def __init__(self, *, fine=True, show_viewer=False):
        if not wp.is_cuda_available():
            raise RuntimeError("The Newton towel backend requires a CUDA-capable NVIDIA GPU")
        self.device = wp.get_device("cuda")
        self.model = rigid_flexiv_model()
        self.data = mj.MjData(self.model)
        self._setup_kinematics()
        self._kinematics_current = False
        tabletop = self.model.geom("tabletop")
        self._table_xy = tabletop.pos[:2].copy()
        self._table_z = float(tabletop.pos[2] + tabletop.size[2])
        self._rest_vertices, faces = towel_grid(fine)
        self._held = [None, None]
        self.arm_planner = None
        self.time = 0.0
        self.ctrl = self.ready_targets.copy()

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        SolverStyle3D.register_custom_attributes(builder)
        builder.default_shape_cfg.mu = 0.6
        self._build_robot(builder)
        self._build_table(builder)
        # Use a flat panel for material coordinates and 0.5 kg/m² for the towel.
        style3d.add_cloth_mesh(
            builder, pos=wp.vec3(0.0), rot=wp.quat_identity(), vel=wp.vec3(0.0),
            vertices=self._rest_vertices.tolist(), indices=faces.ravel().tolist(),
            density=0.5, tri_aniso_ke=wp.vec3(500.0), edge_aniso_ke=wp.vec3(2e-5),
            particle_radius=0.003,
        )
        self.scene = builder.finalize(device=self.device)
        self.scene.soft_contact_ke = 1e4
        self.scene.soft_contact_kd = 0.1
        self.scene.soft_contact_mu = 0.6
        self.state = self.scene.state()
        self._next_state = self.scene.state()
        self.control = self.scene.control()
        self._drive_targets = self.control.joint_target_pos.numpy()
        self._particle_flags = self.scene.particle_flags.numpy()
        self._grasp_vertices = wp.full(2, -1, dtype=int, device=self.device)
        self._grasp_anchors = wp.zeros(2, dtype=wp.vec3, device=self.device)
        self._wrists = wp.array(self._wrist_bodies, dtype=int, device=self.device)
        self._drag_rate = wp.zeros(1, dtype=float, device=self.device)

        self.robot_solver = SolverMuJoCo(
            self.scene, use_mujoco_contacts=True, solver="newton", integrator="implicitfast",
            cone="elliptic", njmax=1000, nconmax=600, iterations=15, ls_iterations=30, impratio=20.0,
        )
        self.cloth_solver = SolverStyle3D(self.scene, iterations=5, two_way_coupling=True)
        self.cloth_solver.precompute(builder)
        self.cloth_solver.collision.radius = 0.0035
        # MuJoCo Warp handles rigid contacts. Newton only needs particle-shape contacts here.
        self.collision = newton.CollisionPipeline(
            self.scene, broad_phase="explicit", soft_contact_margin=0.01, rigid_contact_max=1,
            shape_pairs_filtered=wp.empty(0, dtype=wp.vec2i, device=self.device),
        )
        self.contacts = self.collision.contacts()
        self._reset_states(self._rest_vertices)

        # Capture eight substeps with a fixed pair of state buffers. Keep odd step
        # counts on the regular path for callers that advance one step at a time.
        self._substep()
        self._substep()
        with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
            for _ in range(self.frame_steps):
                self._substep()
        self._graph = capture.graph
        self._graph_state = self.state
        self._reset_states(self._rest_vertices)

    def _build_robot(self, builder):
        builder.add_urdf(
            str(SCENE.with_name("dual_flexiv_pantheon.urdf")),
            floating=False, parse_visuals_as_colliders=False,
        )
        joints = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.joint_label)}
        bodies = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.body_label)}
        self._wrist_bodies = [bodies[f"{side}_link7"] for side in SIDES]
        q_indices = np.empty(self.model.nq, dtype=int)
        for joint in range(self.model.njnt):
            item = self.model.joint(joint)
            name = item.name
            newton_joint = joints[name]
            idx = builder.joint_q_start[newton_joint]
            dof = builder.joint_qd_start[newton_joint]
            q_index = item.qposadr[0]
            q_indices[q_index] = idx
            builder.joint_q[idx] = float(self.ready_pose[q_index])
            builder.joint_target_pos[dof] = float(self.ready_pose[q_index])
            arm = name.split("_")[1].startswith("joint")
            if name in self.joint_names:
                builder.joint_act_mode[dof] = newton.ActuatorMode.POSITION
                builder.joint_target_ke[dof] = 500.0 if arm else 5.0
                builder.joint_target_kd[dof] = 38.0 if arm else 0.10
                builder.joint_armature[dof] = 0.035 if arm else 0.0003
            else:
                builder.joint_act_mode[dof] = newton.ActuatorMode.NONE
        self._q_indices = q_indices
        self._drive_indices = np.array([builder.joint_qd_start[joints[name]] for name in self.joint_names])

        for side in SIDES:
            for finger in FINGERS:
                name = f"{side}_{finger}_joint_4"
                builder.add_equality_constraint_joint(
                    joint1=joints[name], joint2=joints[name[:-1] + "3"], polycoef=[0, 1, 0, 0, 0],
                    label=f"{name}_coupling",
                )
        builder.custom_attributes["mujoco:gravcomp"].values = {i: 1.0 for i in range(builder.body_count)}
        for finger in FINGERS[1:]:
            for palm in builder.body_shapes[bodies["left_base_link"]]:
                for link in builder.body_shapes[bodies[f"left_{finger}_link_2"]]:
                    builder.add_shape_collision_filter_pair(palm, link)
        for side in SIDES:
            for finger in FINGERS[:2]:
                for shape in builder.body_shapes[bodies[f"{side}_{finger}_link_4"]]:
                    builder.shape_material_mu[shape] = 1.4

    def _build_table(self, builder):
        builder.add_ground_plane()
        for geom in range(self.model.ngeom):
            item = self.model.geom(geom)
            if not item.name.startswith("table"):
                continue
            builder.add_shape_box(
                -1, xform=wp.transform(wp.vec3(*item.pos), wp.quat_identity()),
                hx=item.size[0], hy=item.size[1], hz=item.size[2], label=item.name,
            )

    def _reset_states(self, vertices):
        for state in (self.state, self._next_state):
            wp.copy(state.joint_q, self.scene.joint_q)
            state.joint_qd.zero_()
            state.particle_q.assign(np.asarray(vertices, dtype=np.float32))
            state.particle_qd.zero_()
            state.clear_forces()
            newton.eval_fk(self.scene, state.joint_q, state.joint_qd, state)
        self._kinematics_current = False

    def _substep(self):
        previous, current = self.state, self._next_state
        self.collision.collide(previous, self.contacts)
        # The current rigid step receives the cloth reaction from the preceding substep.
        self.robot_solver.step(previous, current, self.control, self.contacts, self.timestep)
        self._move_grasps(previous, current, previous)
        wp.launch(cloth_drag, self.scene.particle_count,
                  inputs=[previous.particle_qd, self.scene.particle_mass, self._drag_rate],
                  outputs=[previous.particle_f], device=self.device)
        self.cloth_solver.step(previous, current, self.control, self.contacts, self.timestep)
        self._move_grasps(previous, current, current)
        self.state, self._next_state = current, previous

    def _move_grasps(self, previous, current, cloth):
        wp.launch(
            follow_wrist, 2,
            inputs=[self._grasp_vertices, self._grasp_anchors, self._wrists,
                    previous.body_q, current.body_q, self.timestep],
            outputs=[cloth.particle_q, cloth.particle_qd], device=self.device,
        )

    def step(self, targets, steps=1):
        targets = np.asarray(targets, dtype=float)
        if targets.shape != self.ctrl.shape or not np.isfinite(targets).all():
            raise ValueError(f"Expected {len(self.ctrl)} finite joint targets in radians")
        steps = index(steps)
        if steps < 0:
            raise ValueError("steps must be non-negative")
        self.ctrl[:] = targets
        drive_targets = targets.astype(self._drive_targets.dtype)
        if np.any(drive_targets != self._drive_targets[self._drive_indices]):
            self._drive_targets[self._drive_indices] = drive_targets
            self.control.joint_target_pos.assign(self._drive_targets)
        remaining = steps
        while remaining:
            self.cloth_solver.rebuild_bvh(self.state)
            if self.state is self._graph_state and remaining >= self.frame_steps:
                wp.capture_launch(self._graph)
                remaining -= self.frame_steps
            else:
                self._substep()
                remaining -= 1
        self.time += steps * self.timestep
        self._kinematics_current = False

    @property
    def qpos(self):
        return self.state.joint_q.numpy()[self._q_indices].astype(float)

    @property
    def towel_vertices(self):
        return self.state.particle_q.numpy().astype(float)

    @property
    def gripping(self):
        return [grasp is not None for grasp in self._held]

    def _reset_clock(self):
        self.time = 0.0

    def _spawn_towel(self, spawn):
        self._held = [None, None]
        self._update_grips()
        self.ctrl[:] = self.ready_targets
        self._drive_targets[self._drive_indices] = self.ctrl
        self.control.joint_target_pos.assign(self._drive_targets)
        self._reset_states(spawn)
        self.cloth_solver.rebuild_bvh(self.state)

    def _attach(self, hand, vertex, anchor):
        self._held[hand] = (vertex, anchor.copy())
        self._update_grips()

    def _release(self, hand):
        self._held[hand] = None
        self._update_grips()

    def _update_grips(self):
        vertices = np.full(2, -1, dtype=np.int32)
        anchors = np.zeros((2, 3), dtype=np.float32)
        flags = self._particle_flags.copy()
        for hand, grasp in enumerate(self._held):
            if grasp is not None:
                vertex, anchor = grasp
                vertices[hand] = vertex
                anchors[hand] = anchor
                flags[vertex] &= ~int(newton.ParticleFlags.ACTIVE)
        self._grasp_vertices.assign(vertices)
        self._grasp_anchors.assign(anchors)
        self.scene.particle_flags.assign(flags)

    def _step_with_drag(self, targets):
        self._drag_rate.fill_(7.0)
        try:
            self.step(targets, steps=self.frame_steps)
        finally:
            self._drag_rate.zero_()

    def _move_planned(self, goal, seconds, *, damp_cloth=False):
        if self.arm_planner is None:
            yield from super()._move_planned(goal, seconds, damp_cloth=damp_cloth)
            return
        live = self.qpos
        commanded = live.copy()
        commanded[self._controlled] = self.ctrl
        moving = np.flatnonzero(np.max(np.abs(goal[self._arms] - commanded[self._arms]), axis=1) > 1e-6)
        if not len(moving):
            yield from super()._move_planned(goal, seconds, damp_cloth=damp_cloth)
            return
        if len(moving) != 1:
            raise RuntimeError("cuMotion task moves must change one arm at a time")
        hand = int(moving[0])
        commanded[self._arms[hand]] = live[self._arms[hand]]
        path = self.arm_planner.plan(hand, commanded, goal, obstacle_pose=live)
        segments = list(zip(path[:-1], path[1:]))
        lengths = np.linalg.norm(np.diff(path[:, self._arms[hand]], axis=0), axis=1)
        for first, last in segments:
            samples = max(2, int(np.ceil(np.max(np.abs(last - first)) / 0.025)))
            self._check_arm_path(hand, first, last, samples=samples)
        total_length = lengths.sum()
        for (_, pose), length in zip(segments, lengths):
            duration = seconds * length / total_length if total_length else seconds / len(segments)
            yield from self._move(pose, duration, damp_cloth=damp_cloth)

    def _lower_grasp_approaches(self, crosses_center):
        # A shallower path can reach low folds across the centerline without
        # bringing the forearm as close to the holding wrist.
        shallow = ((0.08, 0.17, -0.03), (0.05, 0.085, -0.045),
                   (0.025, 0.025, -0.03), (0, 0, -0.018))
        angled = ((30, -30, shallow), (15, -30, shallow), (45, -15, shallow))
        standard = super()._lower_grasp_approaches(crosses_center)
        return angled + standard if crosses_center else standard + angled

    def _follow_arc(self, path, vertex, endpoint):
        for pose in path:
            self._step_with_drag(pose[self._controlled])
            yield
        yield from self._move(path[-1], 0.5, damp_cloth=True)
        # A stretched fold can keep pulling on the arm after the arc stops.
        # Allow the cloth to settle before measuring the endpoint.
        for _ in range(8):
            if np.linalg.norm(self.towel_vertices[vertex] - endpoint) <= 0.015:
                break
            yield from self._move(path[-1], 0.2, damp_cloth=True)

    def _sync_kinematics(self):
        if not self._kinematics_current:
            self.data.qpos[:] = self.qpos
            mj.mj_kinematics(self.model, self.data)
            self._kinematics_current = True

    def _tip_centers(self):
        self._sync_kinematics()
        return super()._tip_centers()

    def _pinch_pose(self, hand):
        self._sync_kinematics()
        return super()._pinch_pose(hand)

    def _grasp_anchor(self, hand, vertex, tolerance=0.010):
        self._sync_kinematics()
        return super()._grasp_anchor(hand, vertex, tolerance)

    def _check_warnings(self):
        if not np.isfinite(self.qpos).all() or not np.isfinite(self.towel_vertices).all():
            raise RuntimeError("Newton produced a non-finite simulation state")


def _show(env, args, lift_targets):
    from newton.viewer import ViewerGL
    from pyglet.window import key

    viewer = ViewerGL(width=1280, height=800, vsync=True)
    viewer.set_model(env.scene)
    viewer.update_shape_colors({
        i: (0.53, 0.38, 0.26) if name == "tabletop" else (0.28, 0.25, 0.22)
        for i, name in enumerate(env.scene.shape_label) if name.startswith("table")
    })
    viewer.set_camera(wp.vec3(2.60, -1.55, 1.95), -22, 138)
    commands = SimpleQueue()
    keys = {key.G: "G", key.R: "R", key.N: "N", key.F8: "F8", key.F9: "F9",
            key._6: "6", key._7: "7", key._8: "8", key._9: "9", key.MINUS: "-", key.EQUAL: "="}
    window = viewer.renderer.window
    points = wp.array(lift_targets, dtype=wp.vec3, device=env.device)
    radii = wp.full(2, 0.019, dtype=float, device=env.device)
    colors = wp.array([(0.08, 0.85, 0.65), (0.25, 0.58, 1.0)], dtype=wp.vec3, device=env.device)
    stopped = False

    def on_key_press(symbol, modifiers):
        nonlocal stopped
        if symbol == key.ESCAPE:
            stopped = True
        elif symbol in keys:
            commands.put(keys[symbol])

    window.push_handlers(on_key_press=on_key_press)

    def move_marker(hand, pos):
        points.assign(lift_targets)

    frames = task_frames(env, args, lift_targets, commands, move_marker)
    try:
        while viewer.is_running() and not stopped:
            start = monotonic()
            next(frames)
            viewer.begin_frame(env.time)
            viewer.log_state(env.state)
            viewer.log_points("/lift_targets", points, radii, colors)
            viewer.end_frame()
            sleep(max(0.0, env.frame_steps * env.timestep - (monotonic() - start)))
    finally:
        viewer.close()


def main():
    with ExitStack() as cleanup:
        def make_env(*, fine, show_viewer, planner):
            env = NewtonTowelEnv(fine=fine, show_viewer=show_viewer)
            if planner == "cumotion":
                from cumotion_planner import CumotionPlanner

                env.arm_planner = CumotionPlanner(env.model, env.ready_pose)
                cleanup.callback(env.arm_planner.close)
                env.engine_name += " + cuMotion"
            return env

        run_task(make_env, _show, fine_default=True, planners=("joint", "cumotion"))


if __name__ == "__main__":
    main()
