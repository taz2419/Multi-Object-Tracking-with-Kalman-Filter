import os
import sys
import traceback

# Ensure module path includes the repo subfolder where dataloading.py lives
ROOT = os.getcwd()
MODULE_DIR = os.path.join(ROOT, 'Multi-Object-Tracking-with-Kalman-Filter')
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from dataloading import (load_calib, load_velodyne_bin, transform_velo_to_cam, 
                    project_to_image, visualize_points_on_image, load_tracking_labels)
import cv2

# Paths provided by the user
CALIB = '/media/taz/One Touch/KITTI/data_tracking_calib/training/calib/0000.txt'
IMAGE = '/media/taz/One Touch/KITTI/data_tracking_image_2/training/image_02/0000/000000.png'
LIDAR = '/media/taz/One Touch/KITTI/data_tracking_velodyne/training/velodyne/0000/000000.bin'
LABEL = '/media/taz/One Touch/KITTI/data_tracking_label_2/training/label_02/0000.txt'

OUT_OVERLAY = os.path.join(ROOT, 'overlay_iteration6.png')


def main():
    try:
        print('Smoke test: loading calibration...')
        calib = load_calib(CALIB)
        print('Calibration keys:', list(calib.keys()))
        if 'Tr_velo_cam' not in calib:
            print('WARNING: Tr_velo_cam not found in calib dict; available keys:', list(calib.keys()))
        else:
            print('Tr_velo_cam shape:', calib['Tr_velo_cam'].shape)
        if 'P2' in calib:
            print('P2 shape:', calib['P2'].shape)
        if 'R_rect' in calib:
            print('R_rect shape:', calib['R_rect'].shape)

        print('\nLoading image...')
        img = cv2.imread(IMAGE)
        if img is None:
            print(f'ERROR: failed to read image at {IMAGE}')
            return 2
        print('Image shape:', img.shape)

        print('\nLoading lidar .bin...')
        pc = load_velodyne_bin(LIDAR)
        print('LiDAR points shape:', pc.shape)

        if 'Tr_velo_cam' not in calib:
            print('ERROR: required transform Tr_velo_cam missing in calibration; aborting')
            return 3

        pc_cam = transform_velo_to_cam(pc, calib['Tr_velo_cam'])
        print('First 5 points in camera coords:\n', pc_cam[:5])

        pts_2d, depths = project_to_image(pc_cam, calib.get('P2'))
        print('Projected points count:', pts_2d.shape[0])

        print('\nLoading tracking labels...')
        tracked_objects = load_tracking_labels(LABEL, frame_id=0)
        print(f'Found {len(tracked_objects)} pedestrians in frame')

        print('\nCreating overlay (saved to', OUT_OVERLAY, ')')
        visualize_points_on_image(img, pts_2d, depths, tracked_objects=tracked_objects,
                              out_path=OUT_OVERLAY, show=False, sample_step=5)
        if os.path.isfile(OUT_OVERLAY):
            print('Overlay saved to', OUT_OVERLAY)
        else:
            print('ERROR: overlay was not created')
            return 4

        print('\nSmoke test completed successfully')
        return 0

    except Exception as e:
        print('Exception during smoke test:')
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
