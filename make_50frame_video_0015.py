#!/usr/bin/env python3
"""Create a 150-frame MP4 from KITTI sequence 0015 and save to the requested output directory.

Saves video to /media/taz/One Touch/project2_3dperception/tracking_progress/path_predicition_sequence_0015.mp4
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

# KITTI sequence 0015 paths
SEQ = '0015'
IMAGE_FOLDER = f'/media/taz/One Touch/KITTI/data_tracking_image_2/training/image_02/{SEQ}'
LIDAR_FOLDER = f'/media/taz/One Touch/KITTI/data_tracking_velodyne/training/velodyne/{SEQ}'
CALIB_FILE = f'/media/taz/One Touch/KITTI/data_tracking_calib/training/calib/{SEQ}.txt'
LABEL_FILE = f'/media/taz/One Touch/KITTI/data_tracking_label_2/training/label_02/{SEQ}.txt'
OUT_DIR = '/media/taz/One Touch/project2_3dperception/tracking_progress'
OUT_VIDEO = os.path.join(OUT_DIR, f'path_predicition_sequence_{SEQ}_pred5s.mp4')
NUM_FRAMES = 150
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
    print(f"Processing first {n} frames of sequence {SEQ}")

    # Use a 5.0s prediction horizon for visualization
    ped_tracker = PedestrianTracker(prediction_horizon_s=5.0)

    # Ensure output directory exists
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
    except Exception as e:
        print(f"Warning: Could not create output directory {OUT_DIR}: {e}", file=sys.stderr)

    video_out = None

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

    return 0


if __name__ == '__main__':
    sys.exit(main())
