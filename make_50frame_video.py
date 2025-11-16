#!/usr/bin/env python3
"""Quick runner: create a 50-frame MP4 from KITTI sequence 0017 using existing utilities.

Saves video to ./sequence_0017_50frames.mp4
"""
import os
import sys
from pathlib import Path

ROOT = os.getcwd()
MODULE_DIR = os.path.join(ROOT, 'Multi-Object-Tracking-with-Kalman-Filter')
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from dataloading import load_calib, load_velodyne_bin, transform_velo_to_cam, project_to_image, visualize_points_on_image, load_tracking_labels
from tracking.pedestrian_tracker import PedestrianTracker
from tracking.visualization_utils import visualize_tracks_with_paths
import cv2
import numpy as np
import json
from tracking import evaluation

# KITTI sequence 0017 paths (adjust if your dataset lives elsewhere)
SEQ = '0017'
IMAGE_FOLDER = f'/media/taz/One Touch/KITTI/data_tracking_image_2/training/image_02/{SEQ}'
LIDAR_FOLDER = f'/media/taz/One Touch/KITTI/data_tracking_velodyne/training/velodyne/{SEQ}'
CALIB_FILE = f'/media/taz/One Touch/KITTI/data_tracking_calib/training/calib/{SEQ}.txt'
LABEL_FILE = f'/media/taz/One Touch/KITTI/data_tracking_label_2/training/label_02/{SEQ}.txt'
OUT_DIR = '/media/taz/One Touch/project2_3dperception/tracking_progress/13_11'
OUT_VIDEO = os.path.join(OUT_DIR, f'path_predicition_sequence_{SEQ}_pred5s.mp4')
NUM_FRAMES = 50
FPS = 10.0


def main():
    # Basic validation
    for p in [IMAGE_FOLDER, LIDAR_FOLDER, CALIB_FILE]:
        if not os.path.exists(p):
            print(f"Error: required path not found: {p}", file=sys.stderr)
            return 1

    calib = load_calib(CALIB_FILE)
    Tr_velo_cam = calib.get('Tr_velo_cam')
    R_rect = calib.get('R_rect')
    P2 = calib.get('P2')

    image_files = sorted([f for f in os.listdir(IMAGE_FOLDER) if f.lower().endswith(('.png','.jpg'))])
    lidar_files = sorted([f for f in os.listdir(LIDAR_FOLDER) if f.lower().endswith('.bin')])

    if len(image_files) == 0 or len(lidar_files) == 0:
        print('No image or lidar files found', file=sys.stderr)
        return 2

    n = min(NUM_FRAMES, len(image_files), len(lidar_files))
    print(f"Processing first {n} frames")

    # Use a 5.0s prediction horizon for visualization
    ped_tracker = PedestrianTracker(prediction_horizon_s=5.0)

    video_out = None

    # Ensure output directory exists
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create output directory {OUT_DIR}: {e}", file=sys.stderr)

    for i in range(n):
        img_path = os.path.join(IMAGE_FOLDER, image_files[i])
        lidar_path = os.path.join(LIDAR_FOLDER, lidar_files[i])

        img = cv2.imread(img_path)
        pc = load_velodyne_bin(lidar_path)
        pc_cam = transform_velo_to_cam(pc, Tr_velo_cam)
        pts_2d, depths = project_to_image(pc_cam, P2, R_rect)

        # Load labels for this frame if available
        tracks = []
        if os.path.isfile(LABEL_FILE):
            tracks = load_tracking_labels(LABEL_FILE, frame_id=i)

        vis = img.copy()
        try:
            tracks_with_history = ped_tracker.update(tracks)
        except Exception:
            tracks_with_history = []

        # Collect per-frame data for evaluation
        # Format expected by evaluation functions: list of dicts with 'position' keys
        if 'tracks_per_frame' not in locals():
            tracks_per_frame = []
        if 'gt_per_frame' not in locals():
            gt_per_frame = []

        frame_tracks = []
        for t in tracks_with_history:
            try:
                frame_tracks.append({
                    'id': t.get('id'),
                    'position': np.array(t.get('position'), dtype=np.float32),
                    'predictions': [np.array(p, dtype=np.float32) for p in t.get('predictions', [])]
                })
            except Exception:
                continue
        tracks_per_frame.append(frame_tracks)

        # Ground-truth objects for this frame
        frame_gt = []
        for obj in tracks:
            try:
                frame_gt.append({
                    'track_id': int(obj.track_id),
                    'position': np.array(obj.location, dtype=np.float32)
                })
            except Exception:
                continue
        gt_per_frame.append(frame_gt)

        if P2 is not None and tracks_with_history:
            vis = visualize_tracks_with_paths(vis, tracks_with_history, P2, R_rect)

        vis = visualize_points_on_image(vis, pts_2d, depths, tracked_objects=tracks, show=False, sample_step=5)

        if video_out is None:
            h, w = vis.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            try:
                video_out = cv2.VideoWriter(OUT_VIDEO, fourcc, FPS, (w, h))
                print(f"Initialized video writer {OUT_VIDEO} ({w}x{h} @ {FPS}fps)")
            except Exception as e:
                print(f"Error: Could not initialize video writer at {OUT_VIDEO}: {e}", file=sys.stderr)
                return 3

        video_out.write(vis)
        print(f"Wrote frame {i+1}/{n}")

    if video_out is not None:
        video_out.release()
        print(f"Saved video to {OUT_VIDEO}")

    # --- Compute metrics ---
    try:
        # Use canonical motmetrics-based evaluation if available
        try:
            mot_summary = evaluation.compute_mot_with_motmetrics(tracks_per_frame, gt_per_frame, distance_threshold=2.0)
        except ImportError:
            # Fallback to simple in-repo implementation
            mot_summary = {
                'warning': 'motmetrics not available, falling back to compute_MOTA/MOTP',
                'MOTA': evaluation.compute_MOTA(tracks_per_frame, gt_per_frame, threshold=2.0),
                'MOTP': evaluation.compute_MOTP(tracks_per_frame, gt_per_frame, threshold=2.0)
            }

        # ADE/FDE: compare predicted trajectories using evaluator that allows partial horizons
        # Build lists of predicted trajectories and corresponding GT trajectories for evaluation
        pred_trajs = []
        gt_trajs = []
        # For each track at each frame try to match to nearest GT and collect future positions
        max_steps = 50  # corresponds to 5s with dt=0.1
        for t_idx, frame_tracks in enumerate(tracks_per_frame):
            for tr in frame_tracks:
                preds = tr.get('predictions', [])
                if not preds:
                    continue
                # Find nearest GT at this frame
                best_gt = None
                best_d = float('inf')
                for g in gt_per_frame[t_idx]:
                    d = np.linalg.norm(tr['position'] - g['position'])
                    if d < best_d:
                        best_d = d
                        best_gt = g['track_id']
                if best_gt is None or best_d > 2.0:
                    continue

                # Collect GT future positions up to available frames
                gt_future = []
                for s in range(1, max_steps+1):
                    f_future = t_idx + s
                    if f_future >= len(gt_per_frame):
                        break
                    pos = None
                    for g in gt_per_frame[f_future]:
                        if g['track_id'] == best_gt:
                            pos = g['position']
                            break
                    if pos is None:
                        break
                    gt_future.append(np.array(pos, dtype=np.float32))

                if len(gt_future) == 0:
                    continue

                pred_arr = np.stack(preds[:len(gt_future)], axis=0)
                gt_arr = np.stack(gt_future, axis=0)
                pred_trajs.append(pred_arr)
                gt_trajs.append(gt_arr)

        traj_metrics = evaluation.evaluate_trajectories(pred_trajs, gt_trajs, time_horizon=5.0)

        metrics = {
            'MOT_summary': mot_summary,
            'Trajectory_metrics': traj_metrics
        }

        metrics_path = os.path.join(OUT_DIR, f'metrics_sequence_{SEQ}_pred5s.json')
        try:
            with open(metrics_path, 'w') as fh:
                json.dump(metrics, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
            print(f"Saved metrics to {metrics_path}")
        except Exception as e:
            print(f"Warning: Failed to save metrics to {metrics_path}: {e}", file=sys.stderr)

        print("Metrics summary:")
        print(json.dumps(metrics, indent=2))
    except Exception as e:
        print(f"Warning: Metrics computation failed: {e}", file=sys.stderr)

    return 0


if __name__ == '__main__':
    sys.exit(main())
