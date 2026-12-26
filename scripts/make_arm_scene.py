# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Build ``modo_sim/physics/assets/arm_push_t.xml``: Push-T pushed by an SO-ARM100 arm.

The arm is the Standard Open Arm-100 (SO-ARM100) by The Robot Studio, in the MJCF description from MuJoCo
Menagerie (``trs_so_arm100``, Apache-2.0; licence and attribution in ``modo_sim/physics/assets/so_arm100/``).
This script copies its kinematic chain and visual meshes into the Push-T scene:

* The arm's links, joint axes, limits and masses are kept; every length is multiplied by ``--scale`` (default
  1.75; inertias by scale^2 for the same mass) so that the tip reaches the whole 63 x 63 cm Push-T pusher workspace from a
  base outside the south rail. Keeping the real masses and a small rotor inertia keeps the tip light, so it
  pushes the block as gently as Push-T's pusher instead of launching it. At scale 1 the tip reaches about 48 cm from the base, which covers only part
  of the table.
* The arm's own geoms are visual only (no collisions). Push-T's pusher cylinder becomes a tool held at the arm's
  tip on a compliant planar mount: the environment pulls it towards the measured tip with Push-T's own pusher
  drive (800 N/m), so the block meets the same light, compliant pusher as in Push-T. The arm moves the tool;
  it is the only part that touches the block.
* Gravity compensation on the arm bodies and position servos let the arm follow joint targets from the
  environment's inverse kinematics.

    python scripts/make_arm_scene.py            # rewrite the scene file
    python scripts/make_arm_scene.py --check    # exit 1 if the committed scene differs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "modo_sim" / "physics" / "assets"
ARM = ASSETS / "so_arm100"
OUT = ASSETS / "arm_push_t.xml"

BASE_POS = (0.0, -0.43, 0.0)   # outside the south rail (inner edge at y = -0.34)
BASE_YAW = 3.14159             # the arm reaches along -y at Rotation = 0; turned to face the table (+y)
TIP_LOCAL = (0.0, -0.105, 0.0)  # end of the fixed jaw, in the Fixed_Jaw frame at scale 1
KP = 10000.0                   # position servo gain (N m / rad); stiff, so the tip tracks the IK target closely
DAMPING = 0.5                  # joint damping (N m s / rad)
ARMATURE = 0.005               # rotor inertia (kg m^2); Menagerie uses 0.1, which makes the tip act like a hammer


def _scale_vec(text: str, s: float) -> str:
    return " ".join(f"{float(v) * s:.6g}" for v in text.split())


def arm_xml(scale: float) -> tuple[str, str, str]:
    """Return (asset, worldbody, actuator) MJCF snippets for the scaled arm."""
    src = ET.parse(ARM / "so_arm100.xml").getroot()
    s = scale
    assets = []
    for mesh in src.find("asset").findall("mesh"):
        name, f = mesh.get("name"), mesh.get("file")
        if "Collision" in name:
            continue
        assets.append(f'    <mesh name="arm_{name}" file="so_arm100/assets/{f}" scale="{s:g} {s:g} {s:g}"/>')
    assets += ['    <material name="arm_white" rgba="0.95 0.95 0.95 1"/>',
               '    <material name="arm_black" rgba="0.12 0.12 0.12 1"/>']

    ranges = {}
    for cls in src.find("default").iter("default"):
        j = cls.find("joint")
        if j is not None and j.get("range"):
            ranges[cls.get("class")] = (j.get("axis"), j.get("range"))

    def body(el: ET.Element, depth: int) -> list[str]:
        pad = "  " * depth
        attrs = [f'name="arm_{el.get("name")}"']
        if el.get("pos"):
            attrs.append(f'pos="{_scale_vec(el.get("pos"), s)}"')
        for k in ("quat", "euler"):
            if el.get(k):
                attrs.append(f'{k}="{el.get(k)}"')
        lines = [f'{pad}<body {" ".join(attrs)} gravcomp="1">']
        inert = el.find("inertial")
        if inert is not None:
            lines.append(f'{pad}  <inertial pos="{_scale_vec(inert.get("pos"), s)}" quat="{inert.get("quat")}" '
                         f'mass="{float(inert.get("mass")):.6g}" '
                         f'diaginertia="{_scale_vec(inert.get("diaginertia"), s ** 2)}"/>')
        j = el.find("joint")
        if j is not None and j.get("name") != "Jaw":
            axis, rng = ranges[j.get("class")]
            lines.append(f'{pad}  <joint name="arm_{j.get("name")}" axis="{axis}" range="{rng}" limited="true" '
                         f'damping="{DAMPING}" armature="{ARMATURE}"/>')
        for g in el.findall("geom"):
            if g.get("class") in ("visual", "motor_visual"):
                mat = "arm_black" if g.get("class") == "motor_visual" else "arm_white"
                lines.append(f'{pad}  <geom type="mesh" mesh="arm_{g.get("mesh")}" material="{mat}" contype="0" '
                             f'conaffinity="0" density="0"/>')
        if el.get("name") == "Fixed_Jaw":
            tip = _scale_vec(" ".join(map(str, TIP_LOCAL)), s)
            lines.append(f'{pad}  <site name="arm_tip" pos="{tip}" size="0.004"/>')
        for child in el.findall("body"):
            if child.get("name") == "Moving_Jaw":
                continue  # the gripper stays closed; the jaw is not needed for pushing
            lines += body(child, depth + 1)
        lines.append(f"{pad}</body>")
        return lines

    base = src.find("worldbody").find("body")
    wb = [f'    <!-- SO-ARM100 (The Robot Studio; MJCF from MuJoCo Menagerie, Apache-2.0), lengths x{s:g} -->',
          f'    <body name="arm_mount" pos="{" ".join(map(str, BASE_POS))}" euler="0 0 {BASE_YAW}">']
    wb += body(base, 3)
    wb.append("    </body>")
    act = []
    for name in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"):
        act.append(f'    <position name="arm_{name}" joint="arm_{name}" kp="{KP:g}" dampratio="1" '
                   f'inheritrange="1"/>')
    return "\n".join(assets), "\n".join(wb), "\n".join(act)


def build(scale: float) -> str:
    """The full arm scene as a string."""
    xml = (ASSETS / "push_t.xml").read_text()
    xml = xml.replace('<mujoco model="modo_push_t">', '<mujoco model="modo_arm_push_t">\n  <!-- Generated by '
                      'scripts/make_arm_scene.py; do not edit by hand. -->', 1)
    asset, worldbody, actuator = arm_xml(scale)
    xml = xml.replace("  </asset>", asset + "\n  </asset>", 1)
    xml = xml.replace("  </worldbody>", worldbody + "\n  </worldbody>", 1)
    xml = xml.replace("  </actuator>", actuator + "\n  </actuator>", 1)
    return xml


def main() -> None:
    """Command line entry point."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scale", type=float, default=1.75)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    xml = build(a.scale)
    if a.check:
        if not OUT.exists() or OUT.read_text() != xml:
            sys.exit(f"{OUT} is out of date: run python scripts/make_arm_scene.py")
        return
    OUT.write_text(xml)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
