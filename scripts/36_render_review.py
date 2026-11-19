"""Render review videos for misclassified validation videos (runs where the extracted frames live, e.g. the L40 box).

For each video in SEC_PROBS_CSV (per-window rows: clip_id, video_id, sec_idx, frames_dir, start_frame, total_frames,
target_h2, prob, folder, file):
  <OUT>/<folder>/<file>/full_with_pose.mp4  whole video (640x360 extracted frames) + MediaPipe 30 fps pose/hands skeleton +
                                            per-second overlay (second, ensemble P(cheat), target, head deviation, contact)
  <OUT>/<folder>/<file>/1s/secNN_p0.xx_target{0,1}.mp4   each 1-s window resized to the LoRA input size 448x256, 30 frames
Usage: 36_render_review.py SEC_PROBS_CSV FRAMES_ROOT MP30_TRAIN_NPZ SIG_TRAIN_NPZ OUT
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

POSE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15),
              (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
              (11, 23), (12, 24), (23, 24)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def draw_pose(img, f):
    H, W = img.shape[:2]
    p = f[:132].astype(np.float32).reshape(33, 4)
    pt = lambda j: (int(p[j, 0] * W), int(p[j, 1] * H))
    for a, b in POSE_EDGES:
        if p[a, 3] > 0.5 and p[b, 3] > 0.5:
            cv2.line(img, pt(a), pt(b), (0, 255, 0), 2, cv2.LINE_AA)
    for j in range(33):
        if p[j, 3] > 0.5:
            col = (0, 0, 255) if j == 0 else ((255, 0, 255) if j in (15, 16, 17, 18, 19, 20, 21, 22) else (0, 200, 255))
            cv2.circle(img, pt(j), 4 if j in (0, 15, 16, 19, 20) else 3, col, -1, cv2.LINE_AA)
    for k in range(2):
        o = 132 + 44 * k
        if f[o] > 0:
            hp = f[o + 2:o + 44].astype(np.float32).reshape(21, 2)
            q = lambda i: (int(hp[i, 0] * W), int(hp[i, 1] * H))
            col = (255, 128, 0) if f[o + 1] > 0.5 else (0, 128, 255)
            for a, b in HAND_EDGES:
                cv2.line(img, q(a), q(b), col, 1, cv2.LINE_AA)
            cv2.circle(img, q(8), 4, (255, 255, 255), -1, cv2.LINE_AA)


def text(img, lines, color=(255, 255, 255)):
    y = 18
    for ln in lines:
        cv2.putText(img, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        y += 18


def main():
    sec_csv, frames_root, mp30_npz, sig_npz, out = sys.argv[1:6]
    s = pd.read_csv(sec_csv)
    mp = np.load(mp30_npz); sig = np.load(sig_npz)
    mi = pd.Series(np.arange(len(mp["ids"])), index=mp["ids"]); si = pd.Series(np.arange(len(sig["ids"])), index=sig["ids"])
    four = cv2.VideoWriter_fourcc(*"mp4v")
    for vid, g in s.sort_values(["video_id", "sec_idx"]).groupby("video_id"):
        d = Path(out) / g.folder.iloc[0] / g.file.iloc[0]
        (d / "1s").mkdir(parents=True, exist_ok=True)
        full = cv2.VideoWriter(str(d / "full_with_pose.mp4"), four, 30, (640, 360))
        for r in g.itertuples():
            fd = Path(frames_root) / r.frames_dir.split("data_frames/", 1)[1]
            clip = cv2.VideoWriter(str(d / "1s" / f"sec{int(r.sec_idx):02d}_p{r.prob:.2f}_target{int(r.target_h2)}.mp4"), four, 30, (448, 256))
            F = mp["feat"][mi[r.clip_id]]; S = sig["feat"][si[r.clip_id]].astype(np.float32)
            for k in range(30):
                img = cv2.imread(str(fd / f"{min(int(r.total_frames), int(r.start_frame) + k):04d}.jpg"))
                if img is None:
                    continue
                clip.write(cv2.resize(img, (448, 256), interpolation=cv2.INTER_AREA))
                draw_pose(img, F[k])
                contact = float(S[k, 3:6].min())
                col = (0, 0, 255) if r.prob >= 0.5 else (255, 255, 255)
                text(img, [f"{vid}", f"sec {int(r.sec_idx):02d}  P(cheat) {r.prob:.2f}  target {int(r.target_h2)}",
                           f"head dev {S[k, 2]:.1f} sd  finger-wrist {contact:.2f}" + ("  CONTACT" if contact < 0.35 else "")], col)
                full.write(img)
            clip.release()
        full.release()
        print("rendered", vid, len(g), "s", flush=True)
    print("RENDER_DONE")


if __name__ == "__main__":
    main()
