"""Randomized towel scene with a two-stage grasp and circular lift."""

import argparse

import numpy as np


SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "little")
# World XYZ targets in SIDES order.
DEFAULT_LIFT_TARGETS = ((0.90, 0.10, 1.60), (0.90, -0.10, 1.60))
ARC_HEIGHT = 1.50


class TowelTask:
    """Shared task, independent of the simulator and its viewer."""

    @property
    def ready_targets(self):
        """Return the 44 joint position commands that hold the ready pose."""
        return self.ready_pose[self._controlled]

    @property
    def towel_clearance(self):
        """Height of the lowest towel vertex above the tabletop in meters."""
        return float(self.towel_vertices[:, 2].min() - self._table_z)

    def _crumpled_towel(self, rng):
        cloth = self._rest_vertices - self._rest_vertices.mean(axis=0)
        # Gather each end, double the bundle over, then tuck one side across it.
        # Each crease has its own heading, position, and closing angle.
        folds = (
            ((0, 0.19), np.pi / 2, (142, 164)),
            ((0, -0.18), -np.pi / 2, (135, 158)),
            ((0, 0.01), np.pi / 2, (118, 149)),
            ((0.035, 0), np.pi, (95, 140)),
        )
        radius = 0.015
        for origin, heading, angle_range in folds:
            heading += rng.uniform(-0.24, 0.24)
            normal = np.array([np.cos(heading), np.sin(heading)])
            crease = origin + rng.uniform(-0.024, 0.024, 2)
            across = np.maximum((cloth[:, :2] - crease) @ normal, 0)
            angle = np.minimum(across / radius, np.deg2rad(rng.uniform(*angle_range)))
            tail = across - radius * angle
            # Bend through a rounded crease, with the remaining flap tangent to it.
            lever = np.median(cloth[:, 2]) + radius - cloth[:, 2]
            new_across = lever * np.sin(angle) + tail * np.cos(angle)
            cloth[:, :2] += (new_across - across)[:, None] * normal
            cloth[:, 2] += lever * (1 - np.cos(angle)) + tail * np.sin(angle)

        yaw = rng.uniform(-np.pi, np.pi)
        rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        center = self._table_xy + rng.uniform(-0.035, 0.035, 2)
        cloth[:, :2] = (cloth[:, :2] - cloth[:, :2].mean(axis=0)) @ rotation.T + center
        cloth[:, 2] += self._table_z + rng.uniform(0.09, 0.15) - cloth[:, 2].min()
        return cloth

    def reset(self, seed=0):
        """Drop a seeded, loosely crumpled towel and return its settled vertices."""
        self.arc_goal = None
        self.arc_error = None
        self.top_lift_error = None
        self.transfer_goal = None
        spawn = self._crumpled_towel(np.random.default_rng(seed))
        self._spawn_towel(spawn)
        timestep = self.timestep
        self.step(self.ready_targets, steps=round(0.8 / timestep))
        # A loose outer flap can still be falling after the pile touches down.
        for _ in range(16):
            before = self.towel_vertices
            self.step(self.ready_targets, steps=round(0.20 / timestep))
            if np.max(np.linalg.norm(self.towel_vertices - before, axis=1)) < 0.003:
                break
        self._reset_clock()
        return self.towel_vertices

    def select_grasp(self):
        """Return the nearer hand index and the highest towel vertex index."""
        vertices = self.towel_vertices
        vertex = int(np.argmax(vertices[:, 2]))
        hands = self._tip_centers()
        hand = int(np.argmin(np.linalg.norm(hands - vertices[vertex], axis=1)))
        return hand, vertex

    def _move(self, goal, seconds, *, damp_cloth=False):
        start = self.ctrl.copy()
        difference = goal[self._controlled] - start
        frames = max(1, round(seconds / (self.frame_steps * self.timestep)))
        for frame in range(1, frames + 1):
            t = frame / frames
            targets = start + t * t * (3 - 2 * t) * difference
            if damp_cloth:
                self._step_with_drag(targets)
            else:
                self.step(targets, steps=self.frame_steps)
            yield

    def _move_planned(self, goal, seconds, *, damp_cloth=False):
        yield from self._move(goal, seconds, damp_cloth=damp_cloth)

    def demo(self, assisted=True, *, lift_target=None, second_lift_target=None):
        """Lift the top vertex, swing the lowest vertex, and transfer the towel."""
        hand, vertex = self.select_grasp()
        other = 1 - hand
        if lift_target is None:
            lift_target = DEFAULT_LIFT_TARGETS[hand]
        if second_lift_target is None:
            second_lift_target = DEFAULT_LIFT_TARGETS[other]
        target = np.asarray(lift_target, dtype=float).copy()
        destination = np.asarray(second_lift_target, dtype=float).copy()
        for position in (target, destination):
            if position.shape != (3,) or not np.isfinite(position).all() or position[2] <= self._table_z:
                raise ValueError("Lift targets must be finite world XYZ points above the tabletop")
        if any(self.gripping):
            raise RuntimeError("Reset the towel before starting another assisted grasp")
        self.arc_goal = None
        self.arc_error = None
        self.top_lift_error = None
        self.transfer_goal = None
        point = self.towel_vertices[vertex]
        initial = self.qpos.copy()
        initial[self._controlled] = self.ctrl
        hand_joints = self._fingers[hand]
        opened, closed = initial.copy(), initial.copy()
        opened[hand_joints] = self._pregrasp[hand_joints]
        closed[hand_joints] = self._pinch[hand_joints]

        # Check the destination before moving and approach the fold from above.
        for pitch in (-60, -75, -90):
            lift_quat, _ = self._grasp_orientation(hand, pitch)
            try:
                lift_seed = self._solve_pose(hand, target, self._pregrasp, closed, wrist_quat=lift_quat)
                break
            except RuntimeError as error:
                lift_error = str(error)
        else:
            raise RuntimeError(lift_error)

        ready_center, ready_quat = self._pinch_pose(hand)
        overhead = self._solve_pose(hand, ready_center + [0, 0, 0.16], initial, initial,
                                    wrist_quat=ready_quat)
        hover_point = point.copy()
        hover_point[0] = max(0.68, hover_point[0])
        hover_point[2] += 0.21
        hover = self._solve_pose(hand, hover_point, self._pregrasp, opened)
        yield from self._move_planned(overhead, 0.80)
        yield from self._move_planned(hover, 1.2)
        point = self.towel_vertices[vertex]
        if assisted:
            # Narrow the pinch while clear of the pile to keep the other fingertips off the folds.
            before_pinch = self._solve_pose(hand, point + [0, 0, 0.075], hover, closed)
        else:
            before_pinch = self._solve_pose(hand, point + [0, 0, 0.04], hover, opened)
        yield from self._move(before_pinch, 0.85)
        pinch = before_pinch
        for height in (0.032, 0.019, 0.013):
            point = self.towel_vertices[vertex]
            pinch = self._solve_pose(hand, point + [0, 0, height], pinch, closed)
            yield from self._move(pinch, 0.29)

        point = self.towel_vertices[vertex]
        anchor = self._grasp_anchor(hand, vertex) if assisted else None
        raised = point.copy()
        raised[2] += 0.09
        above = self._solve_pose(hand, raised, pinch, closed, anchor)
        lift = self._solve_pose(hand, target, lift_seed, closed, anchor, lift_quat)
        if assisted:
            self._attach(hand, vertex, anchor)
        yield from self._move_planned(above, 0.95)
        yield from self._move_planned(lift, 1.25)
        yield from self._move(lift, 0.45)
        self.top_lift_error = np.linalg.norm(self.towel_vertices[vertex] - target)
        if self.top_lift_error > 0.015:
            return
        low, low_anchor = yield from self._lift_lowest(other, vertex, assisted)
        if self.arc_error > 0.015:
            raise RuntimeError("The lower grasp missed the arc endpoint. Both hands will hold their poses")
        yield from self._transfer(hand, low, low_anchor, destination, overhead)

    def _lift_lowest(self, hand, top, assisted):
        # Dampen the pendulum motion before picking from underneath the free end.
        hold = self.qpos.copy()
        hold[self._controlled] = self.ctrl
        yield from self._move(hold, 2.0, damp_cloth=True)
        # Grasping across the centerline can bring the moving wrist under the
        # holding hand. Start from the outside and lower down in this case.
        points = self.towel_vertices
        crosses_center = (1 - 2 * hand) * points[np.argmin(points[:, 2]), 1] < -0.05
        for yaw_delta, pitch, route in self._lower_grasp_approaches(crosses_center):
            points = self.towel_vertices
            low = int(np.argmin(points[:, 2]))
            if low == top:
                raise RuntimeError("The towel has no distinct lower point")
            yaw = (60 if points[low, 2] < 0.98 else 90) + yaw_delta
            approach = self._approach_lowest(hand, low, assisted, yaw, pitch, route)
            history = [self.ctrl.copy()]
            try:
                while True:
                    next(approach)
                    history.append(self.ctrl.copy())
                    yield
            except StopIteration as result:
                pose, fingers, anchor = result.value
                center, start = self.towel_vertices[[top, low]]
                try:
                    path, endpoint = self._plan_arc(hand, center, start, pose, fingers, anchor)
                    break
                except RuntimeError as error:
                    failure = str(error)
            except RuntimeError as error:
                failure = str(error)
            # Retrace the approach with the free hand while holding the top grasp.
            for command in reversed(history[:-1]):
                self._step_with_drag(command)
                yield
            yield from self._move(hold, 0.65, damp_cloth=True)
        else:
            raise RuntimeError(f"Lower grasp could not complete: {failure}")

        if assisted:
            self._attach(hand, low, anchor)
        yield from self._follow_arc(path, low, endpoint)
        self.arc_goal = (low, endpoint)
        self.arc_error = np.linalg.norm(self.towel_vertices[low] - endpoint)
        return low, anchor

    def _follow_arc(self, path, vertex, endpoint):
        for pose in path:
            self.step(pose[self._controlled], steps=self.frame_steps)
            yield
        yield from self._move(path[-1], 0.5)

    def _lower_grasp_approaches(self, crosses_center):
        direct = ((0, 0.14, -0.06), (0, 0.045, -0.055), (0, 0.010, -0.035), (0, 0, -0.018))
        outboard = ((0, 0.22, -0.14), (0, 0.10, -0.11), (0, 0.035, -0.07), (0, 0, -0.035))
        in_front = ((0.13, 0.17, -0.12), (0.10, 0.055, -0.10), (0.045, 0.015, -0.065), (0, 0, -0.035))
        behind = ((-0.10, 0.19, -0.14), (-0.07, 0.08, -0.12), (-0.035, 0.035, -0.065), (0, 0, -0.035))
        direct_approaches = ((0, -35, direct), (-30, -50, direct), (15, -22, direct))
        detours = ((0, -65, outboard), (15, -50, behind), (0, -45, in_front))
        return detours + direct_approaches if crosses_center else direct_approaches + detours

    def _transfer(self, hand, low, anchor, destination, overhead):
        other = 1 - hand
        hold = self.qpos.copy()
        hold[self._controlled] = self.ctrl
        arm, fingers = self._arms[hand], self._fingers[hand]
        release = hold.copy()
        release[fingers] = self._pregrasp[fingers]
        ready = release.copy()
        ready[arm] = self.ready_pose[arm]
        ready[fingers] = self.ready_pose[fingers]
        # Plan both moves before opening the first grasp.
        palm, _ = self._pinch_pose(hand)
        side = 1 - 2 * hand
        self._check_arm_path(hand, hold, release)
        for offset in (0, 0.08, 0.16, None):
            try:
                waypoints = (ready,)
                if offset is None:
                    retreat = release.copy()
                    retreat[arm] = overhead[arm]
                    waypoints = (retreat, ready)
                elif offset:
                    retreat = self._solve_pose(hand, palm + [0, side * offset, 0],
                                               release, release, rotation_weight=0)
                    waypoints = (retreat, ready)
                for start, end in zip((release, *waypoints[:-1]), waypoints):
                    self._check_arm_path(hand, start, end)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"{SIDES[hand].capitalize()} arm cannot return to the ready pose with clearance")

        start = self.towel_vertices[low]
        try:
            pose, transport = ready, []
            for point in np.linspace(start, destination, 16)[1:]:
                pose = self._solve_pose(other, point, pose, ready, anchor, rotation_weight=0)
                self._check_arm_path(other, transport[-1] if transport else ready, pose, samples=3)
                transport.append(pose)
        except RuntimeError:
            # A direct Cartesian path can run into a joint limit. Try a different IK seed.
            for seed in (ready, self._pregrasp, self.ready_pose):
                try:
                    pose = self._solve_pose(other, destination, seed, ready, anchor, rotation_weight=0)
                    self._check_arm_path(other, ready, pose)
                    transport = [pose]
                    break
                except RuntimeError:
                    continue
            else:
                raise RuntimeError(f"{SIDES[other].capitalize()} arm cannot carry the towel to {destination.round(3)} m")

        transport, shake = self._plan_shake(other, anchor, destination, ready, transport)
        self._release(hand)
        yield from self._move(release, 0.35, damp_cloth=True)
        for pose in waypoints:
            yield from self._move_planned(pose, 0.95, damp_cloth=True)
        for pose in transport:
            yield from self._move(pose, 1.95 / len(transport), damp_cloth=True)
        yield from self._move(transport[-1], 0.7)
        self.transfer_goal = (low, destination)
        yield from self._shake_towel(other, low, destination, shake)

    def _plan_shake(self, hand, anchor, target, start, transport):
        # Ease into and out of three shakes centered on the configured target.
        frames = round(1.62 / (self.frame_steps * self.timestep))
        phase = np.linspace(0, 3, frames + 1)[1:]
        ramp = np.minimum(0.5, np.minimum(phase, 3 - phase))
        wave = (0.5 - 0.5 * np.cos(2 * np.pi * ramp)) * np.sin(2 * np.pi * phase)
        movements = [transport]
        for seed in (self.ready_pose, self._pregrasp):
            try:
                pose = self._solve_pose(hand, target, seed, start, anchor, rotation_weight=0)
                self._check_arm_path(hand, start, pose)
                movements.append([pose])
            except RuntimeError:
                continue

        for amplitude in (0.10, 0.075, 0.05):
            for movement in movements:
                hold = pose = movement[-1]
                path = []
                try:
                    for height in target[2] + amplitude * wave:
                        point = np.array([target[0], target[1], height])
                        pose = self._solve_pose(hand, point, pose, hold, anchor, rotation_weight=0)
                        self._check_arm_clearance(hand, pose)
                        path.append(pose)
                except RuntimeError:
                    continue
                return movement, path
        return transport, []

    def _shake_towel(self, hand, vertex, target, path):
        if np.linalg.norm(self.towel_vertices[vertex] - target) > 0.015:
            raise RuntimeError("The towel did not reach the lift target before shaking")
        if not path:
            raise RuntimeError(f"{SIDES[hand].capitalize()} arm cannot shake at the lift target with clearance")

        for pose in path:
            self.step(pose[self._controlled], steps=self.frame_steps)
            yield
        yield from self._move(path[-1], 0.85, damp_cloth=True)

    def _approach_lowest(self, hand, low, assisted, yaw, pitch, route):
        initial = self.qpos.copy()
        initial[self._controlled] = self.ctrl
        closed = initial.copy()
        joints = self._fingers[hand]
        closed[joints] = self._pinch[joints]
        for finger in range(2, 5):
            closed[joints[4 * finger + 1:4 * finger + 4]] = [1.20, 1.05, 1.05]
        side = 1 - 2 * hand
        grasp_quat, tip_offset = self._grasp_orientation(hand, pitch, -side * yaw)
        pose = initial
        for index, (forward, lateral, height) in enumerate(route):
            point = self.towel_vertices[low]
            target = point + [forward, lateral * side, height]
            if index:
                target += tip_offset
            goal = self._solve_pose(hand, target, pose, closed, wrist_quat=grasp_quat)
            self._check_arm_path(hand, pose, goal, samples=16 if index == 0 else 6)
            if index == 0:
                yield from self._move_planned(goal, 1.15, damp_cloth=True)
            else:
                yield from self._move(goal, 0.22, damp_cloth=True)
            pose = goal

        anchor = self._local_pinch[hand]
        for t in np.linspace(0, 1, 60):
            point = self.towel_vertices[low]
            height = route[-1][2] * (1 - min(1, 2 * t))
            goal = self._solve_pose(hand, point + tip_offset + [0, 0, height], pose, closed,
                                    wrist_quat=grasp_quat)
            self._check_arm_path(hand, pose, goal, samples=2)
            self._step_with_drag(goal[self._controlled])
            pose = goal
            yield
            if assisted and t >= 0.4:
                try:
                    anchor = self._grasp_anchor(hand, low, tolerance=0.030)
                    break
                except RuntimeError:
                    pass
        else:
            if assisted:
                anchor = self._grasp_anchor(hand, low, tolerance=0.030)
        return pose, closed, anchor

    def _check_arm_path(self, hand, start, end, samples=16):
        for t in np.linspace(0, 1, samples + 1)[1:]:
            self._check_arm_clearance(hand, start + t * (end - start))

    def _plan_arc(self, hand, center, start, seed, fingers, anchor):
        radial = start - center
        radius = np.linalg.norm(radial)
        if radius < 1e-6:
            raise RuntimeError("The two towel grasp points coincide")

        height = ARC_HEIGHT - center[2]
        frames = round(4.2 / (self.frame_steps * self.timestep))
        time_fraction = np.linspace(0, 1, frames + 1)[1:]
        blend = time_fraction**2 * (3 - 2 * time_fraction)
        side = 1 - 2 * hand
        # Try swinging out toward the free hand, with forward or backward bias
        # if the robot cannot follow the first circle.
        for heading in (0, -np.pi / 6, np.pi / 6, -np.pi / 3, np.pi / 3):
            outward = np.array([np.sin(heading), side * np.cos(heading), 0.])
            tangent = outward - (outward @ radial) * radial / radius**2
            length = np.linalg.norm(tangent)
            if length < 1e-6:
                continue
            tangent *= radius / length
            amplitude = np.hypot(radial[2], tangent[2])
            if amplitude < 1e-6 or abs(height) > amplitude:
                continue

            peak = np.arctan2(tangent[2], radial[2])
            span = np.arccos(height / amplitude)
            angle = min((peak - span) % (2 * np.pi), (peak + span) % (2 * np.pi))
            if angle > np.pi:
                continue
            samples = center + np.cos(angle * blend[:, None]) * radial + np.sin(angle * blend[:, None]) * tangent
            pose, path = seed, []
            try:
                for number, point in enumerate(samples):
                    pose = self._solve_pose(hand, point, pose, fingers, anchor, rotation_weight=0)
                    if number % 8 == 0 or number == len(samples) - 1:
                        self._check_arm_clearance(hand, pose)
                    path.append(pose)
            except RuntimeError:
                continue
            return path, samples[-1]
        raise RuntimeError(f"{SIDES[hand].capitalize()} arm has no reachable arc ending at Z = {ARC_HEIGHT:.2f} m")


def run_task(make_env, show, *, fine_default=False, planners=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="non-negative towel randomization seed")
    parser.add_argument("--check", action="store_true", help="check towel clearance and lift target error headlessly")
    parser.add_argument("--contact-only", action="store_true", help="disable the optional grasp constraint")
    mesh = parser.add_mutually_exclusive_group()
    mesh.add_argument("--fine", action="store_true", help="use the 15 × 31 towel mesh")
    if fine_default:
        mesh.add_argument("--coarse", dest="fine", action="store_false", help="use the 9 × 17 towel mesh")
    parser.set_defaults(fine=fine_default)
    parser.add_argument("--lift-target", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="override both arms' initial lift targets in world meters")
    if planners:
        parser.add_argument("--planner", choices=planners, default=planners[0],
                            help="planner for arm moves between task waypoints")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    options = {"planner": args.planner} if planners else {}
    env = make_env(fine=args.fine, show_viewer=not args.check, **options)
    lift_targets = np.array(DEFAULT_LIFT_TARGETS)
    if args.lift_target is not None:
        lift_targets[:] = args.lift_target
    if not np.isfinite(lift_targets).all() or np.any(lift_targets[:, 2] <= env._table_z):
        parser.error("--lift-target must be finite and above the tabletop")
    env.reset(args.seed)
    if args.check:
        hand, vertex = env.select_grasp()
        lift_target = lift_targets[hand]
        for _ in env.demo(assisted=not args.contact_only, lift_target=lift_target,
                          second_lift_target=lift_targets[1 - hand]):
            if not np.isfinite(env.qpos).all():
                raise RuntimeError("Simulation state became non-finite")
        clearance = env.towel_clearance
        error = env.top_lift_error
        print(f"{env.engine_name} | seed {args.seed} | {SIDES[hand]} hand | vertex {vertex} | "
              f"target error {error * 1000:.1f} mm | towel clearance {100 * clearance:+.1f} cm")
        if not args.contact_only and clearance < 0.025:
            raise RuntimeError("Towel did not lift clear of the tabletop")
        if not args.contact_only and error > 0.015:
            raise RuntimeError("Grasped point did not reach within 15 mm of the lift target")
        if env.arc_goal is not None:
            low, goal = env.arc_goal
            print(f"{SIDES[1 - hand]} hand | vertex {low} | arc endpoint (m) {goal.round(3)} | "
                  f"error {env.arc_error * 1000:.1f} mm")
        if env.transfer_goal is not None:
            low, goal = env.transfer_goal
            error = np.linalg.norm(env.towel_vertices[low] - goal)
            ready_error = np.max(np.abs(env.qpos[env._arms[hand]] - env.ready_pose[env._arms[hand]]))
            print(f"{SIDES[1 - hand]} hand | final target (m) {goal.round(3)} | error {error * 1000:.1f} mm")
            if not args.contact_only and (
                error > 0.015 or ready_error > 0.02
                or env.gripping[hand]
                or not env.gripping[1 - hand]
            ):
                raise RuntimeError("Transfer did not finish with the first arm at ready and the second holding the towel")
        elif not args.contact_only:
            raise RuntimeError("The transfer did not complete")
        env._check_warnings()
    else:
        show(env, args, lift_targets)


TARGET_MOVES = {
    "6": (-0.02, 0, 0), "7": (0.02, 0, 0),
    "8": (0, -0.02, 0), "9": (0, 0.02, 0),
    "-": (0, 0, -0.02), "=": (0, 0, 0.02),
}


def task_frames(env, args, lift_targets, commands, move_marker):
    """Consume viewer commands on the simulation thread, one control frame at a time."""
    seed = args.seed
    motion = None
    ready = True
    edit_hand, _ = env.select_grasp()
    print(f"Seed {seed}. G grasp  |  R reset  |  N next seed")
    print("F8 edit left  |  F9 edit right  |  6/7 X−/+  |  8/9 Y−/+  |  -/= Z−/+ (2 cm)")
    while True:
        while not commands.empty():
            requested = commands.get()
            if requested in ("F8", "F9"):
                edit_hand = int(requested == "F9")
                print(f"Editing {SIDES[edit_hand]} target (m) {lift_targets[edit_hand].round(3)}")
            elif requested in TARGET_MOVES and motion is None:
                updated = lift_targets[edit_hand] + TARGET_MOVES[requested]
                if updated[2] > env._table_z:
                    lift_targets[edit_hand] = updated
                    move_marker(edit_hand, updated)
                    print(f"{SIDES[edit_hand].capitalize()} target (m) {updated.round(3)}")
            elif requested in ("R", "N"):
                seed += requested == "N"
                env.reset(seed)
                motion = None
                ready = True
                print(f"Seed {seed}")
            elif requested == "G" and ready:
                hand, vertex = env.select_grasp()
                lift_target = lift_targets[hand].copy()
                print(f"{SIDES[hand].capitalize()} hand, vertex {vertex}, target (m) {lift_target.round(3)}")
                motion = env.demo(assisted=not args.contact_only, lift_target=lift_target,
                                  second_lift_target=lift_targets[1 - hand].copy())
                grasp_start_time = env.time
                ready = False
        if motion is not None:
            try:
                next(motion)
            except StopIteration:
                motion = None
                print(f"First lift error {env.top_lift_error * 1000:.1f} mm | "
                      f"towel clearance {100 * env.towel_clearance:+.1f} cm")
                if env.arc_goal is not None:
                    _, goal = env.arc_goal
                    print(f"Arc endpoint (m) {goal.round(3)} | error {env.arc_error * 1000:.1f} mm")
                if env.transfer_goal is not None:
                    low, goal = env.transfer_goal
                    error = np.linalg.norm(env.towel_vertices[low] - goal)
                    print(f"Final target (m) {goal.round(3)} | error {error * 1000:.1f} mm")
            except RuntimeError as error:
                print(error)
                motion = None
                ready = env.time == grasp_start_time
        else:
            env.step(env.ctrl, steps=env.frame_steps)
        yield
