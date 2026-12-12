"""Native Genesis robot, cloth geometry and controller checks without CUDA."""

from importlib.util import find_spec
import unittest

import numpy as np

if find_spec("genesis") is None:
    raise unittest.SkipTest("Run with .venv-genesis/bin/python")

import genesis as gs
from genesis_robot import add_table, robot_description
from genesis_towel_env import GenesisTowelEnv, _cloth_material, _grid, _vertex_order
from towel_task import DEFAULT_LIFT_TARGETS


class GenesisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not gs._initialized:
            gs.init(backend=gs.cpu, logging_level="error")
        # Build real rigid scenes without asking the CUDA backend to simulate cloth.
        env = cls.env = GenesisTowelEnv.__new__(GenesisTowelEnv)
        env.scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=env.timestep))
        add_table(env.scene)
        desc = robot_description(env.scene, gs.materials.Rigid(gravity_compensation=1.0))
        env.robot = env.scene.sim.add_entity(desc=desc)
        env.scene.build()
        env._setup_robot(desc)

    @classmethod
    def tearDownClass(cls):
        cls.env._planning_scene.destroy()
        cls.env.scene.destroy()

    def test_ready_and_lift(self):
        env = self.env
        self.assertEqual(env.robot.n_dofs, 54)
        self.assertEqual(len(env.joint_names), 44)
        self.assertEqual(len(env.robot.equalities), 10)
        np.testing.assert_allclose(env.qpos, env.ready_pose)
        np.testing.assert_allclose(env._tip_centers(), [[1.02818, 0.36812, 0.94720],
                                                       [1.03032, -0.36792, 0.94930]], atol=1e-5)
        for hand, target in enumerate(DEFAULT_LIFT_TARGETS):
            env._check_arm_clearance(hand, env.ready_pose)
            quat, _ = env._grasp_orientation(hand, -60)
            pose = env._solve_pose(hand, np.array(target), env._pregrasp, env._pinch, wrist_quat=quat)
            env._check_arm_clearance(hand, pose)
        np.testing.assert_allclose(env.qpos, env.ready_pose)

    def test_mesh_and_material(self):
        material = _cloth_material()
        self.assertAlmostEqual(material.rho * 2 * material.thickness * 0.75 * 0.35, 0.13125)
        for fine, count, triangles in ((False, 153, 256), (True, 465, 840)):
            vertices, faces = _grid(fine)
            self.assertEqual(vertices.shape, (count, 3))
            self.assertEqual(faces.shape, (triangles, 3))
            np.testing.assert_allclose(np.ptp(vertices, axis=0), [0.35, 0.75, 0])
            a, b, c = vertices[faces].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            self.assertTrue((normals[:, 2] > 0).all())
            self.assertAlmostEqual(normals[:, 2].sum() / 2, 0.35 * 0.75)

    def test_constraint_lifecycle(self):
        env = self.env
        env._rest_vertices, _ = _grid(False)
        imported = env._rest_vertices[::-1].copy()
        env._order = _vertex_order(env._rest_vertices, imported)
        env._held = [None, None]
        active = np.zeros(len(imported), dtype=int)
        strength = np.zeros(len(imported))
        aim = np.zeros_like(imported)
        arrays = (active, aim, strength, imported)
        env._drag = False
        env._fold = env._crumpled_towel(np.random.default_rng(0))
        env._set_targets(*arrays)
        np.testing.assert_allclose(aim[env._order], env._fold)
        env._fold = None
        env._set_targets(*arrays)
        self.assertFalse(active.any())
        for hand, vertex in enumerate((12, 136)):
            env._attach(hand, vertex, env._local_pinch[hand])
        env._set_targets(*arrays)
        np.testing.assert_array_equal(np.flatnonzero(active[env._order]), [12, 136])
        env._release(0)
        env._drag = True
        env._set_targets(*arrays)
        np.testing.assert_allclose(aim[env._order[136]], env._pinch_pose(1)[0])
        np.testing.assert_allclose(aim[env._order[12]], imported[env._order[12]])
        env._drag = False
        env._set_targets(*arrays)
        np.testing.assert_array_equal(np.flatnonzero(active[env._order]), [136])
        env._release(1)


if __name__ == "__main__":
    unittest.main()
