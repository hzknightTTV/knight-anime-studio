"""Draw an OpenPose (COCO-18) skeleton image for ControlNet pose conditioning.

Prompt tags alone do not reliably force a full-body composition - a pose
skeleton does. The skeleton is drawn with the canonical OpenPose limb colors
and joint markers that pose ControlNets were trained on.

Usage:
  python scripts/pose_skeleton.py --out pose.png [--width 832 --height 1216]
      [--head-y 0.06] [--shoulder-y 0.17] [--hip-y 0.47] [--ankle-y 0.94]
      [--arm-angle 12] [--leg-spread 0.05] [--limb-width 6]
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

# COCO-18 keypoint order (1-based in the OpenPose spec, 0-based here):
# 0 nose, 1 neck, 2 Rsho, 3 Relb, 4 Rwri, 5 Lsho, 6 Lelb, 7 Lwri,
# 8 Rhip, 9 Rkne, 10 Rank, 11 Lhip, 12 Lkne, 13 Lank, 14 Reye, 15 Leye, 16 Rear, 17 Lear
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
         (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
          (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
          (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
          (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=1216)
    ap.add_argument("--head-y", type=float, default=0.06)
    ap.add_argument("--shoulder-y", type=float, default=0.17)
    ap.add_argument("--hip-y", type=float, default=0.47)
    ap.add_argument("--knee-y", type=float, default=0.71)
    ap.add_argument("--ankle-y", type=float, default=0.94)
    ap.add_argument("--shoulder-w", type=float, default=0.10)
    ap.add_argument("--hip-w", type=float, default=0.055)
    ap.add_argument("--arm-angle", type=float, default=12.0, help="degrees away from the body")
    ap.add_argument("--leg-spread", type=float, default=0.05)
    ap.add_argument("--limb-width", type=int, default=12)
    ap.add_argument("--joint-radius", type=int, default=9)
    args = ap.parse_args()

    W, H = args.width, args.height
    canvas = np.zeros((H, W, 3), np.uint8)
    cx = W / 2.0

    def pt(xf, yf):
        return (int(cx + xf * W), int(yf * H))

    a = np.radians(args.arm_angle)
    arm_dx = np.sin(a) * 0.26
    pts = {
        0: pt(0, args.head_y),
        1: pt(0, args.shoulder_y),
        2: pt(-args.shoulder_w, args.shoulder_y + 0.01),
        3: pt(-args.shoulder_w - arm_dx * 0.55, (args.shoulder_y + args.hip_y) / 2 - 0.02),
        4: pt(-args.shoulder_w - arm_dx, args.hip_y - 0.05),
        5: pt(args.shoulder_w, args.shoulder_y + 0.01),
        6: pt(args.shoulder_w + arm_dx * 0.55, (args.shoulder_y + args.hip_y) / 2 - 0.02),
        7: pt(args.shoulder_w + arm_dx, args.hip_y - 0.05),
        8: pt(-args.hip_w, args.hip_y),
        9: pt(-args.leg_spread, args.knee_y),
        10: pt(-args.leg_spread, args.ankle_y),
        11: pt(args.hip_w, args.hip_y),
        12: pt(args.leg_spread, args.knee_y),
        13: pt(args.leg_spread, args.ankle_y),
        14: pt(-0.022, args.head_y - 0.012),
        15: pt(0.022, args.head_y - 0.012),
        16: pt(-0.032, args.head_y - 0.004),
        17: pt(0.032, args.head_y - 0.004),
    }

    for i, (a_i, b_i) in enumerate(LIMBS):
        col = COLORS[i % len(COLORS)]
        cv2.line(canvas, pts[a_i], pts[b_i], col, args.limb_width, cv2.LINE_AA)
        cv2.circle(canvas, pts[a_i], args.joint_radius, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, pts[b_i], args.joint_radius, col, -1, cv2.LINE_AA)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, canvas)
    print(f"[pose] {args.out} {W}x{H} keypoints={len(pts)} limbs={len(LIMBS)}")


if __name__ == "__main__":
    main()
