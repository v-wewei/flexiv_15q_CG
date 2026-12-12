"""View the dual-arm model at a fixed pose. Press P to toggle the pinch."""
import argparse
from pathlib import Path
import time

import mujoco


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="load and check joint names without a window")
    args = parser.parse_args()
    model_path = Path(__file__).resolve().parent / "robot_model" / "dual_flexiv_handq15.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    keys = [model.key(name).id for name in ("arms_start_hands_open", "arms_start_hands_pinch")]
    mujoco.mj_resetDataKeyframe(model, data, keys[0])
    mujoco.mj_forward(model, data)
    if args.check:
        for side in ("left", "right"):
            for index in range(1, 8):
                model.joint(f"{side}_joint{index}")
            for finger in ("thumb", "index", "middle", "ring", "little"):
                for index in range(1, 4):
                    model.joint(f"{side}_{finger}_joint_{index}")
        print(f"OK: 14 arm joints, 30 active hand joints, {model.nmesh} mesh assets.")
        return

    from mujoco import viewer

    pinch = False
    requested = False

    def on_key(keycode):
        nonlocal requested
        if keycode in (ord("P"), ord("p")):
            requested = True

    with viewer.launch_passive(model, data, key_callback=on_key) as window:
        window.cam.lookat[:] = (0.22, 0, 1.36)
        window.cam.distance = 2.3
        window.cam.azimuth = 145
        window.cam.elevation = -16
        while window.is_running():
            if requested:
                requested = False
                pinch = not pinch
                with window.lock():
                    mujoco.mj_resetDataKeyframe(model, data, keys[pinch])
                    mujoco.mj_forward(model, data)
            window.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
