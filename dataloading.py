import numpy as np
import cv2
import os

def load_velodyne_bin(bin_path):
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)  # x,y,z,intensity
    return points[:, :3]

def load_calib(calib_path):
    calib = {}
    with open(calib_path, 'r') as f:
        for line in f:
            if ':' in line:
                key, val = line.split(':', 1)
                values = np.array([float(x) for x in val.strip().split()])
                if 'P' in key:
                    calib[key] = values.reshape(3, 4)
                elif key == 'Tr_velo_to_cam':
                    calib[key] = values.reshape(3, 4)
                else:
                    calib[key] = values
    return calib

def transform_velo_to_cam(pc_velo, Tr_velo_to_cam):
    pc_hom = np.hstack((pc_velo, np.ones((pc_velo.shape[0], 1))))
    Tr_extended = np.vstack((Tr_velo_to_cam, [0,0,0,1]))
    pc_cam = (Tr_extended @ pc_hom.T).T
    return pc_cam[:, :3]

def project_to_image(pc_cam, P):
    pc_hom = np.hstack((pc_cam, np.ones((pc_cam.shape[0], 1))))
    pts_2d = (P @ pc_hom.T).T
    pts_2d = pts_2d[:, :2] / pts_2d[:, 2:3]
    return pts_2d

def batch_process(sequence_folder, calib_file):
    calib = load_calib(calib_file)
    Tr_velo_to_cam = calib['Tr_velo_to_cam']

    P2 = calib['P2']

    image_folder = os.path.join(sequence_folder, 'image_02')
    lidar_folder = os.path.join(sequence_folder, 'velodyne')

    image_files = sorted([f for f in os.listdir(image_folder) if f.endswith('.png') or f.endswith('.jpg')])
    lidar_files = sorted([f for f in os.listdir(lidar_folder) if f.endswith('.bin')])

    for img_file, lidar_file in zip(image_files, lidar_files):
        image_path = os.path.join(image_folder, img_file)
        lidar_path = os.path.join(lidar_folder, lidar_file)

        image = cv2.imread(image_path)
        pc_velo = load_velodyne_bin(lidar_path)

        pc_cam = transform_velo_to_cam(pc_velo, Tr_velo_to_cam)
        pts_2d = project_to_image(pc_cam, P2)

        # Visualization overlay (optional)
        for pt in pts_2d:
            u, v = int(pt[0]), int(pt[1])
            if 0 <= u < image.shape[1] and 0 <= v < image.shape[0]:
                cv2.circle(image, (u, v), 1, (0, 255, 0), -1)

        cv2.imshow('Projection', image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

# Example usage:
# sequence_folder = '/Volumes/One Touch/KITTI/data_tracking/sequence_0000'
# calib_file = '/Volumes/One Touch/KITTI/data_tracking/calib/0000.txt'
# batch_process(sequence_folder, calib_file)
