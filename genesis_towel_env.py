"""Native Genesis IPC physics and viewer for the dual-arm towel task."""

from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event

import genesis as gs
import numpy as np

from genesis_robot import GenesisRobot, _link_pose, add_table, robot_description
from towel_task import FINGERS, SIDES, TowelTask, run_task, task_frames


def _grid(fine):
    rows, cols = (15, 31) if fine else (9, 17)
    x, y = np.meshgrid(np.linspace(-0.175, 0.175, rows), np.linspace(-0.375, 0.375, cols), indexing="ij")
    vertices = np.column_stack((x.ravel() + 0.85, y.ravel(), np.full(x.size, 0.76)))
    cells = np.arange(x.size).reshape(x.shape)[:-1, :-1].reshape(-1, 1)
    faces = (cells + [0, cols, cols + 1, 0, cols + 1, 1]).reshape(-1, 3)
    return vertices, faces


def _write_grid(vertices, faces, path):
    with path.open("w") as stream:
        for vertex in vertices:
            print("v", *vertex, file=stream)
        for face in faces:
            print("f", *(face + 1), file=stream)


def _cloth_material():
    young, poisson, thickness = 200000.0, 0.3, 0.0015
    # libuipc uses a one-sided thickness radius and half the plate rigidity.
    return gs.materials.FEM.Cloth(E=young, nu=poisson, thickness=thickness / 2,
                                  rho=0.13125 / (0.75 * 0.35 * thickness), friction_mu=0.6,
                                  bending_stiffness=young * thickness**3 / (24 * (1 - poisson**2)))


def _vertex_order(rest, imported):
    """Map task indices to the imported mesh, even if the OBJ loader reordered it."""
    if imported.shape != rest.shape:
        raise ValueError("Genesis changed the towel vertex count")
    distances = np.linalg.norm(rest[:, None] - imported, axis=2)
    order = distances.argmin(axis=1)
    if len(np.unique(order)) != len(rest) or distances.min(axis=1).max() > 1e-6:
        raise ValueError("Genesis towel coordinates differ from the task grid")
    return order


class GenesisTowelEnv(GenesisRobot, TowelTask):
    engine_name = "Genesis IPC"
    timestep = 0.002
    frame_steps = 8
    _table_xy = np.array([0.85, 0.0])
    _table_z = 0.72

    def __init__(self, *, fine=False, show_viewer=False):
        if not gs._initialized:
            gs.init(backend=gs.cpu, logging_level="warning")
        self._rest_vertices, self._faces = _grid(fine)
        self._held = [None, None]
        self._show_viewer = show_viewer
        self.time = 0.0
        self._fold = None
        self._drag = False
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.timestep),
            coupler_options=gs.options.IPCCouplerOptions(
                newton_tolerance=0.1, newton_translation_tolerance=1.0,
                newton_semi_implicit_enable=False, n_linesearch_iterations=8,
                linesearch_report_energy=False, linear_system_tolerance=1e-3,
                contact_enable=True, contact_d_hat=0.001, contact_resistance=1e7,
                constraint_strength_translation=100.0, constraint_strength_rotation=100.0,
                # The rigid solver handles the robot and table. Adjacent finger
                # housings overlap by design and cannot form IPC barrier pairs.
                enable_rigid_rigid_contact=False, enable_rigid_ground_contact=False,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.65, -1.65, 2.05), camera_lookat=(0.65, 0.0, 1.0), camera_fov=42,
            ),
            show_viewer=show_viewer,
        )
        add_table(self.scene)
        fingers = tuple(f"{side}_{finger}_link_{i}" for side in SIDES
                        for finger in FINGERS for i in (2, 3, 4))
        material = gs.materials.Rigid(coup_type="two_way_soft_constraint", coup_links=fingers,
                                      gravity_compensation=1.0, coup_friction=1.4)
        desc = robot_description(self.scene, material)
        self.robot = self.scene.sim.add_entity(desc=desc)
        with TemporaryDirectory(prefix="flexiv_ipc_") as folder:
            grid_path = Path(folder) / "towel.obj"
            _write_grid(self._rest_vertices, self._faces, grid_path)
            self.cloth = self.scene.add_entity(
                gs.morphs.Mesh(file=str(grid_path)),
                material=_cloth_material(),
                surface=gs.surfaces.Plastic(color=(0.92, 0.88, 0.78, 1.0)),
            )
            # Genesis 1.5 retrieves IPC positions into FEM after every step.
            # Register the movable vertex constraints in IPC itself before world.init.
            coupler = self.scene.sim.coupler
            if not hasattr(coupler, "_add_fem_entities_to_ipc"):
                raise RuntimeError("Incompatible Genesis IPC API. Use requirements-genesis.txt")
            coupler._add_fem_entities_to_ipc = self._register_towel
            try:
                self.scene.build()
            finally:
                del coupler._add_fem_entities_to_ipc
        self._setup_robot(desc)
        self.ctrl = self.ready_targets.copy()

    @property
    def qpos(self):
        return self.ready_pose + self.robot.get_dofs_position().cpu().numpy()

    @property
    def towel_vertices(self):
        return self.cloth.get_verts_pos().cpu().numpy()[self._order].astype(float)

    @property
    def gripping(self):
        return [grasp is not None for grasp in self._held]

    def _reset_clock(self):
        self.time = 0.0

    def _register_towel(self):
        """Single cloth, single environment specialization of the Genesis IPC build hook."""
        import uipc
        from uipc.constitution import (DiscreteShellBending, ElasticModuli2D, SoftPositionConstraint,
                                      StrainLimitingBaraffWitkinShell)

        coupler = self.scene.sim.coupler
        vertices = self.cloth.init_positions.detach().cpu().numpy().astype(np.float64)
        self._order = _vertex_order(self._rest_vertices, vertices)
        faces = self._order[self._faces].reshape(-1, 3).astype(np.int32)
        mesh = uipc.geometry.trimesh(vertices, faces)
        uipc.geometry.label_surface(mesh)
        contact = coupler._ipc_contact_tabular.create("towel")
        coupler._ipc_cloth_contacts[self.cloth] = contact
        contact.apply_to(mesh)

        material = self.cloth.material
        shell, bending, grips = StrainLimitingBaraffWitkinShell(), DiscreteShellBending(), SoftPositionConstraint()
        for law in (shell, bending, grips):
            coupler._ipc_constitution_tabular.insert(law)
        shell.apply_to(mesh, moduli=ElasticModuli2D.youngs_poisson(material.E, material.nu),
                       mass_density=material.rho, thickness=material.thickness)
        bending.apply_to(mesh, bending_stiffness=material.bending_stiffness)
        grips.apply_to(mesh, 100.0)
        for name, value in (("solver_type", "cloth"), ("entity_idx", "0"), ("env_idx", "0")):
            mesh.meta().create(name, value)
        obj = coupler._ipc_objects.create("towel")
        obj.geometries().create(mesh)
        coupler._ipc_animator.insert(obj, self._animate_towel)

    def _animate_towel(self, info):
        import uipc

        geo = info.geo_slots()[0].geometry()
        attrs = geo.vertices()
        active = uipc.view(attrs.find(uipc.builtin.is_constrained)).reshape(-1)
        aim = uipc.view(attrs.find(uipc.builtin.aim_position)).reshape(-1, 3)
        strength = uipc.view(attrs.find("strength_ratio")).reshape(-1)
        self._set_targets(active, aim, strength, geo.positions().view().reshape(-1, 3))

    def _set_targets(self, active, aim, strength, positions):
        active.fill(0)
        if self._fold is not None:
            active.fill(1)
            strength.fill(0.1)
            aim[self._order] = self._fold
            return
        if self._drag:
            # A spring to x(t) adds implicit drag m * 7 * (x(t+dt)-x(t)) / dt.
            active.fill(1)
            strength.fill(7 * self.timestep)
            aim[:] = positions
        for hand, grasp in enumerate(self._held):
            if grasp is not None:
                vertex, anchor = grasp
                index = self._order[vertex]
                pos, rotation = _link_pose(self._wrists[hand])
                aim[index] = pos + rotation.apply(anchor)
                active[index] = 1
                strength[index] = 100.0

    def _attach(self, hand, vertex, anchor):
        self._held[hand] = (vertex, anchor.copy())

    def _release(self, hand):
        self._held[hand] = None

    def _spawn_towel(self, spawn):
        self._held = [None, None]
        self.scene.reset()
        arms = np.isin(self._controlled, self._arms)
        self.robot.set_dofs_kp(np.where(arms, 500.0, 5.0), self._controlled)
        self.robot.set_dofs_kv(np.where(arms, 38.0, 0.10), self._controlled)
        # Start from flat rest lengths. Gather through IPC contact so the seeded
        # folds cannot be initialized with intersecting triangles.
        duration = round(0.6 / self.timestep)
        try:
            for frame in range(1, duration + 1):
                t = min(1.0, frame / (0.9 * duration))
                self._fold = self._rest_vertices + (t * t * (3 - 2 * t)) * (spawn - self._rest_vertices)
                self.step(self.ready_targets)
        finally:
            self._fold = None

    def _step_with_drag(self, targets):
        self._drag = True
        try:
            self.step(targets, steps=self.frame_steps)
        finally:
            self._drag = False

    def step(self, targets, steps=1):
        targets = np.asarray(targets, dtype=float)
        if targets.shape != self.ctrl.shape or not np.isfinite(targets).all():
            raise ValueError(f"Expected {len(self.ctrl)} finite joint targets in radians")
        self.ctrl[:] = targets
        self.robot.control_dofs_position(targets - self.ready_targets, self._controlled)
        for _ in range(steps):
            self.scene.step(update_visualizer=self._show_viewer)
            self._check_warnings()
            self.time += self.timestep

    def _check_warnings(self):
        if not self.scene.sim.coupler._ipc_world.is_valid():
            raise RuntimeError("Genesis IPC reported an invalid simulation state")


def _show(env, args, lift_targets):
    from genesis.vis.keybindings import Key, KeyAction, Keybind

    scene = env.scene
    viewer = scene.viewer
    if viewer is None:
        raise RuntimeError("Genesis viewer unavailable. Use --check for headless simulation.")
    commands, stopped = SimpleQueue(), Event()
    keys = (Key.G, Key.R, Key.N, Key.F8, Key.F9, Key._6, Key._7, Key._8, Key._9, Key.MINUS, Key.EQUAL)
    viewer.register_keybinds(
        *(Keybind(f"towel_{key.name}", key, KeyAction.RELEASE, callback=commands.put,
                  args=(str(key).upper(),)) for key in keys),
        Keybind("quit_towel", Key.ESCAPE, KeyAction.RELEASE, callback=stopped.set),
        overwrite=True,
    )
    colors = ((0.08, 0.85, 0.65, 0.9), (0.25, 0.58, 1.0, 0.9))
    markers = [None, None]

    def move_marker(hand, pos):
        if markers[hand] is not None:
            scene.clear_debug_object(markers[hand])
        markers[hand] = scene.draw_debug_sphere(pos=pos, radius=0.019, color=colors[hand])

    for hand, pos in enumerate(lift_targets):
        move_marker(hand, pos)
    viewer.update(force=True)
    frames = task_frames(env, args, lift_targets, commands, move_marker)
    try:
        while not stopped.is_set() and viewer.is_alive():
            next(frames)
    finally:
        viewer.stop()


if __name__ == "__main__":
    run_task(GenesisTowelEnv, _show)
