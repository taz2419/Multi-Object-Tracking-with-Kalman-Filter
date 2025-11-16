"""Data loading and visualization utilities for KITTI-like sequences.

This module provides functions to load velodyne .bin files, parse calibration files,
transform LiDAR points into camera coordinates, project them into the image plane,
and visualize (overlay) the projected points on camera images. It also includes a
small CLI for batch processing a KITTI-like sequence folder.
"""

import os
import sys
import argparse
from typing import Tuple, Optional, List, Dict

import numpy as np
import cv2
from tracking.pedestrian_tracker import PedestrianTracker
from tracking.visualization_utils import visualize_tracks_with_paths

class TrackedObject:
    """Represents a tracked object from KITTI label."""
    def __init__(self, frame_id: int, track_id: int, obj_type: str,
                 truncated: float, occluded: int, alpha: float,
                 bbox: Tuple[float, float, float, float],
                 dimensions: Tuple[float, float, float],
                 location: Tuple[float, float, float],
                 rotation_y: float, score: Optional[float] = None):
        self.frame_id = frame_id
        self.track_id = track_id
        self.obj_type = obj_type
        self.truncated = truncated
        self.occluded = occluded
        self.alpha = alpha
        self.bbox = bbox  # (left, top, right, bottom)
        self.dimensions = dimensions  # (height, width, length)
        self.location = location  # (x, y, z) in camera coordinates
        self.rotation_y = rotation_y
        self.score = score


def load_velodyne_bin(bin_path: str) -> np.ndarray:
    """Load a KITTI velodyne .bin file and return an (N,3) array of (x,y,z)."""
    if not os.path.isfile(bin_path):
        raise IOError(f"LiDAR file not found: {bin_path}")
    
    try:
        pts = np.fromfile(bin_path, dtype=np.float32)
        
        # Check if file is empty
        if pts.size == 0:
            print(f"Warning: Empty velodyne file: {bin_path}", file=sys.stderr)
            return np.zeros((0, 3), dtype=np.float32)
            
        # Validate file format
        if pts.size % 4 != 0:
            raise ValueError(f"Unexpected velodyne .bin size for {bin_path}")
        
        # Reshape and extract XYZ
        pts = pts.reshape(-1, 4)
        xyz = pts[:, :3].copy()  # Make a copy to ensure contiguous array
        
        # Basic sanity check on point values
        valid_mask = np.all(np.isfinite(xyz), axis=1) & np.all(np.abs(xyz) < 1000, axis=1)
        if not np.all(valid_mask):
            print(f"Warning: Found invalid point coordinates in {bin_path}", file=sys.stderr)
            # Filter out invalid points
            xyz = xyz[valid_mask]
            
        return xyz
        
    except (IOError, ValueError) as e:
        print(f"Error reading velodyne file {bin_path}: {e}", file=sys.stderr)
        return np.zeros((0, 3), dtype=np.float32)


def load_tracking_labels(label_path: str, frame_id: Optional[int] = None) -> List[TrackedObject]:
    """Load KITTI tracking labels from a file.
    
    Args:
        label_path: Path to the label file
        frame_id: Optional frame ID to filter for (if None, will load frame 0)
    
    Returns:
        List of TrackedObject instances for all valid tracked objects
    
    Format of tracking label file (space-separated):
        frame_id track_id obj_type truncated occluded alpha bbox[4] dim[3] loc[3] rot_y [score]
    """
    if not os.path.isfile(label_path):
        print(f"Warning: Label file not found: {label_path}", file=sys.stderr)
        return []
    
    frame_to_load = 0 if frame_id is None else frame_id
    objects = []
    
    try:
        with open(label_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    parts = line.strip().split()
                    if len(parts) < 15:
                        continue
                    
                    # Parse frame ID and check if we want this frame
                    curr_frame = int(parts[0])
                    if curr_frame != frame_to_load:
                        continue
                        
                    # Check object type
                    obj_type = parts[2]
                    if obj_type not in ['Car', 'Van', 'Truck', 'Pedestrian', 'Person_sitting', 'Cyclist']:
                        continue
                    
                    # Skip DontCare labels
                    track_id = int(parts[1])
                    if track_id == -1:
                        continue
                    
                    # Parse remaining fields
                    truncated = float(parts[3])
                    occluded = int(parts[4])
                    alpha = float(parts[5])
                    bbox = tuple(map(float, parts[6:10]))  # left, top, right, bottom
                    dimensions = tuple(map(float, parts[10:13]))  # height, width, length
                    location = tuple(map(float, parts[13:16]))  # x, y, z in camera coords
                    rot_y = float(parts[16])
                    score = float(parts[17]) if len(parts) >= 18 else None
                    
                    # Basic validation using numpy for array comparison
                    bbox_arr = np.array(bbox)
                    loc_arr = np.array(location)
                    bbox_valid = np.all(np.logical_and(bbox_arr > -10000, bbox_arr < 10000))
                    loc_valid = np.all(np.logical_and(loc_arr > -10000, loc_arr < 10000))
                    
                    if not (bool(bbox_valid) and bool(loc_valid)):
                        print(f"Warning: Skipping object with invalid coordinates in frame {frame_to_load}", file=sys.stderr)
                        continue
                        
                    # Skip fully truncated or heavily occluded objects
                    if float(truncated) > 0.8 or int(occluded) > 2:
                        continue
                    
                    obj = TrackedObject(
                        frame_id=curr_frame,
                        track_id=track_id,
                        obj_type=obj_type,
                        truncated=truncated,
                        occluded=occluded,
                        alpha=alpha,
                        bbox=bbox,
                        dimensions=dimensions,
                        location=location,
                        rotation_y=rot_y,
                        score=score
                    )
                    objects.append(obj)
                    
                except (ValueError, IndexError) as e:
                    print(f"Warning: Invalid data format in line {line_num} of {label_path}: {e}", file=sys.stderr)
                    continue
                
                except Exception as e:
                    print(f"Warning: Failed to parse line {line_num} in {label_path}: {e}", file=sys.stderr)
                    continue
                    
    except Exception as e:
        print(f"Error reading label file {label_path}: {e}", file=sys.stderr)
        return []
    
    if not objects:
        print(f"Note: No valid objects found in frame {frame_to_load} of {label_path}", file=sys.stderr)
    
    return objects

def load_calib(calib_path: str) -> dict:
    """Parse KITTI-style calibration file into a dict.
    
    The calibration file contains:
    - P0-P3: 3x4 projection matrices after rectification
    - R_rect_00: 3x3 rectifying rotation to make image planes co-planar
    - Tr_velo_cam: 3x4 matrix from velodyne to camera coordinates
    - Tr_imu_velo: 3x4 matrix from IMU to velodyne coordinates
    """
    if not os.path.isfile(calib_path):
        raise IOError(f"Calibration file not found: {calib_path}")
    
    calib = {}
    print("\nDebug: Starting calibration file loading")
    
    try:
        with open(calib_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    # Handle space-separated key value pairs
                    parts = line.strip().split(None, 1)
                    if len(parts) != 2:
                        continue
                        
                    key, val = parts
                    
                    # Remove trailing colon if present
                    key = key.rstrip(':').strip()
                    print(f"Debug: Processing calibration key: {key}")
                    
                    # Parse all numbers, skipping line if any value is invalid
                    try:
                        vals = [float(x) for x in val.strip().split()]
                        vals = np.array(vals, dtype=np.float32)
                        print(f"Debug: Parsed values for {key}, shape={vals.shape}")
                    except ValueError as e:
                        print(f"Warning: Invalid number in calibration file {calib_path} line {line_num}: {e}", file=sys.stderr)
                        continue
                    
                    # Validate and reshape arrays based on key type
                    if key.startswith('P'):
                        if vals.size != 12:
                            print(f"Warning: Invalid projection matrix size in {calib_path} line {line_num}", file=sys.stderr)
                            continue
                        calib[key] = vals.reshape(3, 4)
                        print(f"Debug: Added projection matrix {key}")
                        
                    elif key == 'R_rect':
                        if vals.size != 9:
                            print(f"Warning: Invalid rectification matrix size in {calib_path} line {line_num}", file=sys.stderr)
                            continue
                        calib[key] = vals.reshape(3, 3)
                        print(f"Debug: Added rectification matrix")
                        
                    elif key == 'Tr_velo_cam':
                        if vals.size != 12:
                            print(f"Warning: Invalid velodyne to camera transform size in {calib_path} line {line_num}", file=sys.stderr)
                            continue
                        calib[key] = vals.reshape(3, 4)
                        print(f"Debug: Added velodyne to camera transform")
                        
                    else:
                        calib[key] = vals
                        print(f"Debug: Added other calibration data {key}")
                        
                except Exception as e:
                    print(f"Warning: Failed to parse line {line_num} in {calib_path}: {e}", file=sys.stderr)
                    continue
                    
    except Exception as e:
        raise IOError(f"Error reading calibration file {calib_path}: {e}")
        
    # Verify required matrices are present and valid
    required_keys = ['P2', 'Tr_velo_cam']
    print(f"Debug: Checking required keys: {', '.join(required_keys)}")
    print(f"Debug: Available keys: {', '.join(calib.keys())}")
    
    for key in required_keys:
        if key not in calib:
            raise KeyError(f"Required calibration matrix '{key}' not found in {calib_path}")
        else:
            print(f"Debug: Found required key {key}, shape={calib[key].shape}")
    
    return calib


def transform_velo_to_cam(pc_velo: np.ndarray, Tr_velo_cam: np.ndarray) -> np.ndarray:
    """Transform velodyne points from LiDAR to camera coordinate frame.
    
    Args:
        pc_velo: (N,4) array of points in velodyne frame (x,y,z,reflectance)
        Tr_velo_cam: (3,4) transformation matrix from velodyne to camera
        
    Returns:
        (N,3) array of points in camera frame
    """
    try:
        # Input validation - check types and ensure they are arrays
        if not isinstance(pc_velo, np.ndarray) or not isinstance(Tr_velo_cam, np.ndarray):
            print("Warning: Invalid input types", file=sys.stderr)
            return np.zeros((0, 3), dtype=np.float32)
            
        # Validate point cloud shape    
        if not (pc_velo.ndim == 2 and pc_velo.shape[1] >= 3):
            print(f"Warning: Invalid point cloud shape {pc_velo.shape}", file=sys.stderr)
            return np.zeros((0, 3), dtype=np.float32)
            
        # Extract XYZ coordinates (first 3 columns)
        points = np.ascontiguousarray(pc_velo[:, :3], dtype=np.float32)
        
        # Create homogeneous coordinates
        points_hom = np.hstack([
            points, 
            np.ones((points.shape[0], 1), dtype=np.float32)
        ])
        
        # Process transformation matrix - validate shape first
        if not (Tr_velo_cam.shape in [(3, 4), (4, 4)]):
            print(f"Warning: Invalid transform shape {Tr_velo_cam.shape}", file=sys.stderr)
            return np.zeros((0, 3), dtype=np.float32)
            
        # Create 4x4 transform
        transform = Tr_velo_cam if Tr_velo_cam.shape == (4, 4) else np.vstack([
            Tr_velo_cam,
            [0, 0, 0, 1]
        ])
        
        # Ensure transform is float32 and contiguous
        transform = np.ascontiguousarray(transform, dtype=np.float32)
        
        # Apply transformation
        points_cam = np.dot(points_hom, transform.T)
        
        # Check for any invalid points
        if points_cam.size > 0:  # Only check if we have points
            finite_mask = np.all(np.isfinite(points_cam), axis=1)
            if not np.all(finite_mask):  # Use np.all() explicitly
                print("Warning: Found invalid points after transformation", file=sys.stderr)
                points_cam = points_cam[finite_mask]
            
        # Extract and return XYZ coordinates with float32 dtype
        return np.ascontiguousarray(points_cam[:, :3], dtype=np.float32)
        
    except Exception as e:
        print(f"Warning: Transform failed: {e}", file=sys.stderr)
        return np.zeros((0, 3), dtype=np.float32)


def project_to_image(pc_cam: np.ndarray, P: np.ndarray, R_rect: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D camera points to image plane.
    
    Args:
        pc_cam: (N,3) array of points in camera frame
        P: (3,4) camera projection matrix (P_rect_xx)
        R_rect: (3,3) rectifying rotation matrix (R_rect_00), optional
    
    Returns:
        pts_2d: (M,2) array of projected image points (M <= N)
        depths: (M,) array of corresponding depths
    
    Note:
        Full projection pipeline: image_point = P_rect_xx * R_rect_00 * (R|T)_velo_to_cam * velodyne_point
        R_rect is optional because the points may already be in rectified coordinates
    """
    try:
        # Input validation
        if not (isinstance(pc_cam, np.ndarray) and isinstance(P, np.ndarray)):
            print("Warning: Invalid input types", file=sys.stderr)
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
            
        # Validate shapes
        if len(pc_cam.shape) != 2 or pc_cam.shape[1] != 3:
            print(f"Warning: Invalid points shape {pc_cam.shape}", file=sys.stderr)
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
            
        if P.shape != (3, 4):
            print(f"Warning: Invalid projection matrix shape {P.shape}", file=sys.stderr)
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
            
        # Convert to float32 and ensure contiguous
        pc_cam = np.ascontiguousarray(pc_cam, dtype=np.float32)
        P = np.ascontiguousarray(P, dtype=np.float32)
        
        # Apply rectification if provided
        if R_rect is not None:
            if R_rect.shape != (3, 3):
                print("Warning: Invalid rectification matrix shape, skipping rectification", file=sys.stderr)
            else:
                # Convert to float32 and ensure contiguous
                R_rect = np.ascontiguousarray(R_rect, dtype=np.float32)
                # Apply rectification
                pc_cam = np.dot(R_rect, pc_cam.T).T
                
        # Add homogeneous coordinate
        pc_hom = np.hstack([pc_cam, np.ones((pc_cam.shape[0], 1), dtype=np.float32)])
        
        # Project points (3xN matrix multiplication)
        pts_proj = np.dot(P, pc_hom.T).T  # Returns (N,3)
        
        # Get depths (z coordinates)
        depths = pts_proj[:, 2].copy()
        
        # Create validity mask
        depth_mask = depths > 0
        finite_mask = np.isfinite(pts_proj).all(axis=1)
        valid_mask = np.logical_and(depth_mask, finite_mask)
        
        if not valid_mask.any():
            print("Warning: No valid points after projection", file=sys.stderr)
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
            
        # Filter to valid points
        if not np.any(valid_mask):
            print("Warning: No valid points after depth check", file=sys.stderr)
            return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)
            
        pts_valid = pts_proj[valid_mask]
        depths_valid = depths[valid_mask]
        
        # Divide x,y by z for projection
        z = pts_valid[:, 2:3]  # Keep 2D shape for broadcasting
        pts_2d = pts_valid[:, :2] / z
        
        # Final validation
        finite_proj = np.isfinite(pts_2d).all(axis=1)
        pts_2d = pts_2d[finite_proj]
        depths_valid = depths_valid[finite_proj]
        
        return np.ascontiguousarray(pts_2d, dtype=np.float32), np.ascontiguousarray(depths_valid, dtype=np.float32)
        
    except Exception as e:
        print(f"Warning: Projection failed: {e}", file=sys.stderr)
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32)


def draw_tracked_objects(image: np.ndarray, objects: List[TrackedObject], 
                       color: Tuple[int, int, int] = (0, 255, 0)) -> np.ndarray:
    """Draw bounding boxes and IDs for tracked objects on an image."""
    # Input validation
    if image is None or not isinstance(image, np.ndarray):
        return np.zeros((480, 640, 3), dtype=np.uint8)
    if not objects:
        return image.copy()
    
    # Create output image
    vis = image.copy()
    h, w = vis.shape[:2]

    # Define colors for different object types. Pedestrians get a high-contrast magenta border.
    type_colors = {
        'Car': (255, 0, 0),      # Red
        'Van': (255, 0, 0),      
        'Truck': (255, 0, 0),    
        'Pedestrian': (200, 0, 200),    # Magenta border
        'Person_sitting': (200, 0, 200), 
        'Cyclist': (255, 255, 0)      # Yellow
    }

    # Process each object
    for obj in objects:
        try:
            # Get object color
            obj_color = type_colors.get(obj.obj_type, color)

            # Validate and convert bbox to numpy array
            bbox = np.array(obj.bbox, dtype=np.float32)
            if bbox.size != 4:
                continue

            # Clip to image bounds
            x1, y1, x2, y2 = bbox
            x1 = int(np.clip(x1, 0, w-1))
            x2 = int(np.clip(x2, 0, w-1))
            y1 = int(np.clip(y1, 0, h-1))
            y2 = int(np.clip(y2, 0, h-1))

            # Skip invalid boxes
            if float(x2) <= float(x1) or float(y2) <= float(y1):
                continue

            # Calculate box thickness based on distance and object type
            z_dist = float(obj.location[2])
            base_thickness = 2 if z_dist <= 0 else max(1, min(5, int(5 * (1 - min(z_dist, 50)/50))))
            thickness = base_thickness + (2 if obj.obj_type in ['Pedestrian', 'Person_sitting'] else 0)

            # Draw colored border with increased thickness for pedestrians
            try:
                cv2.rectangle(vis, (x1, y1), (x2, y2), obj_color, thickness)
            except Exception:
                pass
            # (Contrast tweaks removed) keep only the colored border for now

            # Create label text
            label_parts = []
            if obj.obj_type:
                label_parts.append(obj.obj_type)
            label_parts.append(f"ID:{obj.track_id}")
            if z_dist > 0:
                label_parts.append(f"{z_dist:.1f}m")
            label = " ".join(label_parts)

            # Calculate text dimensions and draw label with stronger contrast
            font = cv2.FONT_HERSHEY_SIMPLEX
            # Make labels smaller to avoid clutter
            font_scale = 0.5
            font_thickness = 1
            (txt_w, txt_h), _ = cv2.getTextSize(label, font, font_scale, font_thickness)

            # Draw label text directly (no filled background) for simplicity
            try:
                cv2.putText(vis, label, (x1+3, y1-3), font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)
            except Exception:
                pass

        except Exception as e:
            print(f"Warning: Failed to draw object: {e}", file=sys.stderr)
            continue

    return vis

def visualize_points_on_image(image: np.ndarray, pts_2d: np.ndarray, 
                          depths: Optional[np.ndarray] = None,
                          tracked_objects: Optional[List[TrackedObject]] = None,
                          out_path: Optional[str] = None, show: bool = True, 
                          sample_step: int = 1,
                          lidar_point_radius: int = 1,
                          lidar_point_alpha: float = 0.25,
                          background_darkness: float = 1.0) -> np.ndarray:
    """Overlay projected 2D points on an image with tuned contrast for pedestrians.

    Args:
        background_darkness: Multiplier [0..1] applied to the base image to darken it
            before drawing overlays. Lower values make foreground overlays pop more.
    """
    # Input validation
    if not isinstance(image, np.ndarray) or image.ndim != 3:
        print("Warning: Invalid image input", file=sys.stderr)
        return np.zeros((480, 640, 3), dtype=np.uint8)
        
    # Create output image (no background darkening)
    overlay = image.copy()
    h, w = overlay.shape[:2]

    # Draw LiDAR points on a separate transparent layer so we can blend and keep
    # them visually subtle (this makes path lines and boxes easier to see).
    points_layer = np.zeros_like(overlay)
    try:
        if isinstance(pts_2d, np.ndarray) and pts_2d.size > 0:
            # Apply sampling if needed
            points = pts_2d[::sample_step] if sample_step > 1 else pts_2d

            # Handle depths with sampling
            if depths is not None and depths.size > 0:
                point_depths = depths[::sample_step] if sample_step > 1 else depths
            else:
                point_depths = None

            # Validate points array
            if points.ndim != 2 or points.shape[1] != 2:
                raise ValueError(f"Invalid points shape: {points}")

            # Convert to integers and create mask
            xs = points[:, 0].astype(np.int32)
            ys = points[:, 1].astype(np.int32)

            # Create mask for valid points
            valid_x = np.logical_and(xs >= 0, xs < w)
            valid_y = np.logical_and(ys >= 0, ys < h)
            valid_mask = np.logical_and(valid_x, valid_y)

            if np.any(valid_mask):
                xs = xs[valid_mask]
                ys = ys[valid_mask]

                # Create a transparent points layer
                points_layer = np.zeros_like(overlay, dtype=np.uint8)

                if point_depths is not None:
                    depths_filtered = point_depths[valid_mask]
                    d = np.clip(depths_filtered, 0, 50)  # fixed range: 0-50m
                    norm = 1.0 - (d / 50.0)
                    colors = cv2.applyColorMap((255 * norm).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)

                    # Draw smaller colored points onto the points_layer
                    for (x, y), c in zip(zip(xs, ys), colors):
                        try:
                            cv2.circle(points_layer, (int(x), int(y)), 1, (int(c[0]), int(c[1]), int(c[2])), -1, lineType=cv2.LINE_AA)
                        except Exception as e:
                            print(f"Warning: Failed to draw colored point: {e}", file=sys.stderr)
                else:
                    # Draw monochrome points smaller and lighter
                    for x, y in zip(xs, ys):
                        try:
                            cv2.circle(points_layer, (int(x), int(y)), 1, (50, 150, 50), -1, lineType=cv2.LINE_AA)
                        except Exception as e:
                            print(f"Warning: Failed to draw point: {e}", file=sys.stderr)

                # Do not pre-blend the points layer; blend later once with configured alpha
                pass

    except Exception as e:
        print(f"Warning: Failed to draw points: {e}", file=sys.stderr)
    
    # Final blend using specified lidar alpha (single blend)
    try:
        overlay = cv2.addWeighted(overlay, 1.0, points_layer, float(np.clip(lidar_point_alpha, 0.0, 1.0)), 0)
    except Exception:
        overlay = cv2.add(overlay, points_layer)

    # Handle tracked objects (draw boxes/labels on top)
    if tracked_objects:
        try:
            overlay = draw_tracked_objects(overlay, tracked_objects)
        except Exception as e:
            print(f"Warning: Failed to draw tracked objects: {e}", file=sys.stderr)
    
    # Handle output
    if out_path:
        try:
            out_dir = os.path.dirname(out_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            cv2.imwrite(out_path, overlay)
        except Exception as e:
            print(f"Warning: Failed to save visualization: {e}", file=sys.stderr)
    
    if show:
        try:
            cv2.imshow('Overlay', overlay)
            cv2.waitKey(1)  # Non-blocking wait
        except Exception as e:
            print(f"Warning: Failed to show visualization: {e}", file=sys.stderr)
    
    return overlay


class LastFrameData:
    """Class to store the last processed frame data."""
    def __init__(self):
        self.image = None
        self.pts_2d = np.zeros((0, 2), dtype=np.float32)
        self.depths = np.zeros(0, dtype=np.float32)

def batch_process(sequence_folder: Optional[str] = None,
                image_folder: Optional[str] = None,
                lidar_folder: Optional[str] = None,
                calib_file: Optional[str] = None,
                label_file: Optional[str] = None,
                sample_step: int = 1,
                show: bool = True,
                save_last_overlay: bool = True,
                output_dir: Optional[str] = None) -> None:
    """Process and visualize a KITTI-like sequence.

    Args:
        sequence_folder: Path to KITTI sequence folder
        image_folder: Path to image folder (alt to sequence_folder)
        lidar_folder: Path to LiDAR folder (alt to sequence_folder)
        calib_file: Path to calibration file (required)
        label_file: Path to tracking labels file
        sample_step: Point sampling rate (default: 1)
        show: Show visualization windows (default: True)
        save_last_overlay: Save final frame overlay (default: True)
        output_dir: Directory to save visualizations
    """
    # Initialize arrays to store data
    images = []
    point_clouds = []
    tracked_objects_list = []
    
    # Initialize last frame data
    last_frame = LastFrameData()
    # Initialize arrays to store data
    images = []
    point_clouds = []
    calibration = None
    tracked_objects_list = []
    
    # Initialize last frame data
    last_frame = LastFrameData()
    
    # Initialize video writer
    video_out = None
    
    try:
        # Input validation
        if calib_file is None:
            raise ValueError('calib_file is required')
            
        print("\nLoading calibration...")
        calib = load_calib(calib_file)
        
        # Get calibration matrices
        Tr_velo_cam = calib.get('Tr_velo_cam')  # velodyne to camera transform
        R_rect = calib.get('R_rect')  # rectification matrix
        P2 = calib.get('P2')  # projection matrix for left color camera
        
        # Validate calibration matrices
        if Tr_velo_cam is None or not isinstance(Tr_velo_cam, np.ndarray) or Tr_velo_cam.shape != (3, 4):
            raise ValueError('Invalid or missing Tr_velo_cam matrix')
            
        if R_rect is None or not isinstance(R_rect, np.ndarray) or R_rect.shape != (3, 3):
            print("Warning: Invalid or missing rectification matrix, proceeding without rectification", file=sys.stderr)
            R_rect = None
            
        if P2 is None or not isinstance(P2, np.ndarray) or P2.shape != (3, 4):
            raise ValueError('Invalid or missing projection matrix P2')
            
        # Ensure matrices are float32 and contiguous
        Tr_velo_cam = np.ascontiguousarray(Tr_velo_cam, dtype=np.float32)
        if R_rect is not None:
            R_rect = np.ascontiguousarray(R_rect, dtype=np.float32)
        P2 = np.ascontiguousarray(P2, dtype=np.float32)

        # Handle folder paths
        if sequence_folder:
            image_folder = image_folder or os.path.join(sequence_folder, 'image_02')
            lidar_folder = lidar_folder or os.path.join(sequence_folder, 'velodyne')

        if image_folder is None or lidar_folder is None:
            raise ValueError('Either sequence_folder or both image_folder and lidar_folder must be provided')
            
        if not os.path.isdir(image_folder):
            raise IOError(f'Image folder not found: {image_folder}')
        if not os.path.isdir(lidar_folder):
            raise IOError(f'Lidar folder not found: {lidar_folder}')

        # Get sorted file lists
        print("\nScanning for synchronized data...")
        try:
            image_files = sorted([f for f in os.listdir(image_folder) 
                                if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            lidar_files = sorted([f for f in os.listdir(lidar_folder) 
                                if f.lower().endswith('.bin')])

            print(f"Found {len(image_files)} image files and {len(lidar_files)} lidar files")

            if len(image_files) == 0:
                raise IOError(f'No images found in {image_folder}')
            if len(lidar_files) == 0:
                raise IOError(f'No lidar .bin files found in {lidar_folder}')
        except Exception as e:
            print(f"Error scanning files: {e}", file=sys.stderr)
            raise

        # Check for misalignment
        if abs(len(image_files) - len(lidar_files)) > 5:
            print('Warning: image and lidar counts differ significantly:')
            print(f'  Images: {len(image_files)}')
            print(f'  LiDAR: {len(lidar_files)}')

        # Create output directory if specified
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            print(f"\nOutput directory: {output_dir}")

        # First load all data into arrays
        print("\nLoading sequence data...")
        for frame_idx, (img_file, lidar_file) in enumerate(zip(image_files, lidar_files)):
            try:
                # Load image
                image_path = os.path.join(image_folder, img_file)
                image = cv2.imread(image_path)
                if image is None:
                    print(f'Warning: failed to read image {image_path}', file=sys.stderr)
                    continue
                images.append(image)
                
                # Load LiDAR data
                lidar_path = os.path.join(lidar_folder, lidar_file)
                pc_velo = load_velodyne_bin(lidar_path)
                point_clouds.append(pc_velo)
                
                # Load tracking labels if available
                if label_file and os.path.isfile(label_file):
                    try:
                        print(f"\nDebug: Attempting to load labels from {label_file} for frame {frame_idx}")
                        curr_objects = load_tracking_labels(label_file, frame_id=frame_idx)
                        print(f"Debug: Loaded {len(curr_objects)} objects for frame {frame_idx}")
                        if not curr_objects:
                            print("Debug: No objects loaded - checking file content:")
                            with open(label_file, 'r') as f:
                                first_few_lines = [next(f) for _ in range(5)]
                                print("First few lines of label file:")
                                for line in first_few_lines:
                                    print(f"  {line.strip()}")
                    except Exception as e:
                        print(f'Warning: Failed to load labels for frame {frame_idx}: {e}', file=sys.stderr)
                        curr_objects = []
                else:
                    if not os.path.isfile(label_file):
                        print(f"Debug: Label file not found: {label_file}")
                    curr_objects = []
                tracked_objects_list.append(curr_objects)
                
            except Exception as e:
                print(f'Warning: Failed to load frame {frame_idx}: {e}', file=sys.stderr)
                continue

        # Convert to numpy arrays for efficiency
        if images:  # Check if we have any images before converting
            images = np.array(images)
            print(f"\nLoaded {len(images)} frames")
        else:
            print("Warning: No images were loaded")
        
        # Instantiate pedestrian tracker to maintain per-track history
        ped_tracker = PedestrianTracker()

        # Process frames
        for frame_idx in range(len(images)):
            try:
                image = images[frame_idx]
                pc_velo = point_clouds[frame_idx]
                curr_objects = tracked_objects_list[frame_idx]
                
                # Process LiDAR data
                print(f"\nProcessing frame {frame_idx}")
                print(f"Debug: Starting LiDAR processing, points shape={pc_velo.shape}")
                
                # Transform to camera frame
                pc_cam = transform_velo_to_cam(pc_velo, Tr_velo_cam)
                print(f"Debug: Transformed to camera frame, shape={pc_cam.shape}")
                
                # Project to image plane with rectification if available
                pts_2d, depths = project_to_image(pc_cam, P2, R_rect)
                print(f"Debug: Projected to image, pts_2d shape={pts_2d.shape}, depths shape={depths.shape}")
                
                # Handle potential None values
                pts_to_plot = pts_2d if (isinstance(pts_2d, np.ndarray) and pts_2d.size > 0) else np.zeros((0, 2))
                depths_to_plot = depths if (isinstance(depths, np.ndarray) and depths.size > 0) else np.zeros(0)
                print(f"Debug: Final arrays - pts_to_plot shape={pts_to_plot.shape}, depths_to_plot shape={depths_to_plot.shape}")
                
                # Subsample points if needed
                if sample_step > 1 and pts_to_plot.size > 0:
                    pts_to_plot = pts_to_plot[::sample_step]
                    depths_to_plot = depths_to_plot[::sample_step] if depths_to_plot.size > 0 else depths_to_plot
                
                # Create visualization
                try:
                    print(f"Debug: pts_to_plot shape={pts_to_plot.shape if pts_to_plot is not None else 'None'}")
                    print(f"Debug: depths_to_plot shape={depths_to_plot.shape if depths_to_plot is not None else 'None'}")
                    print(f"Debug: tracked_objects type={type(curr_objects)}, len={len(curr_objects)}")
                    print(f"Debug: image shape={image.shape if image is not None else 'None'}")
                    
                    # Set up output path if we're saving frames
                    out_path = None
                    if output_dir:
                        frame_name = os.path.splitext(image_files[frame_idx])[0]
                        out_path = os.path.join(output_dir, f'overlay_{frame_name}.png')
                    
                    # Draw path history first using PedestrianTracker
                    vis = image.copy()
                    try:
                        tracks_with_history = ped_tracker.update(curr_objects)
                    except Exception:
                        tracks_with_history = []

                    if P2 is not None and tracks_with_history:
                        vis = visualize_tracks_with_paths(vis, tracks_with_history, P2, R_rect)
                    
                    vis = visualize_points_on_image(
                        image=vis,
                        pts_2d=pts_to_plot,
                        depths=depths_to_plot,
                        tracked_objects=curr_objects,
                        out_path=out_path,
                        show=show
                    )
                    
                    # Write frame to video
                    if frame_idx == 0:
                        # Initialize video writer on first frame
                        h, w = vis.shape[:2]
                        out_dir = '/media/taz/One Touch/project2_3dperception/tracking_progress'
                        os.makedirs(out_dir, exist_ok=True)
                        seq_name = os.path.basename(image_folder.rstrip('/'))
                        video_path = os.path.join(out_dir, f'path_predicition_sequence_{seq_name}_pred5s.mp4')
                        video_out = cv2.VideoWriter(video_path,
                                                  cv2.VideoWriter_fourcc(*'mp4v'),
                                                  10.0, (w, h))
                        print(f"\nInitialized video output: {video_path}")
                    
                    if video_out is not None:
                        video_out.write(vis)
                    
                    # Store last frame data
                    last_frame.image = image.copy()
                    last_frame.pts_2d = pts_to_plot.copy()
                    last_frame.depths = depths_to_plot.copy()
                    
                    # Check for quit
                    if show and cv2.waitKey(10) & 0xFF == ord('q'):
                        break
                        
                except Exception as e:
                    print(f'Warning: Failed to create visualization for frame {frame_idx}: {e}', file=sys.stderr)
                    continue
                    
            except Exception as e:
                print(f'Warning: Failed to process frame {frame_idx}: {e}', file=sys.stderr)
                continue

    except Exception as e:
        print(f"Error in batch processing: {e}", file=sys.stderr)
        raise

    finally:
        # Release video writer if it was created
        if video_out is not None:
            video_out.release()
            print("\nVideo file saved successfully")
            
        if show:
            cv2.destroyAllWindows()

        # Save last frame overlay if requested
        if save_last_overlay and last_frame.image is not None:
            save_dir = output_dir or os.path.dirname(image_folder) or '.'
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, 'overlay_last.png')
            
            try:
                vis = visualize_points_on_image(
                    image=last_frame.image,
                    pts_2d=last_frame.pts_2d,
                    depths=last_frame.depths,
                    tracked_objects=[],  # Empty list for last frame
                    out_path=out_path,
                    show=False,
                    sample_step=1
                )
                print(f"\nSaved last frame overlay to: {out_path}")
                
            except Exception as e:
                print(f"Warning: Failed to save last overlay: {e}", file=sys.stderr)


def _build_argparser():
    p = argparse.ArgumentParser(description='Project KITTI velodyne points into images and visualize')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--sequence_folder', help='KITTI sequence folder containing image_02 and velodyne')
    g.add_argument('--image_folder', help='Path to image folder (mutually exclusive with --sequence_folder)')
    p.add_argument('--lidar_folder', help='Path to lidar/velodyne folder (required if --image_folder is used)')
    p.add_argument('--calib_file', required=True, help='Path to calibration text file')
    p.add_argument('--no_show', action='store_true', help='Do not display windows')
    p.add_argument('--sample', type=int, default=1, help='Subsample points when visualizing (default 1 = all)')
    p.add_argument('--save_last', action='store_true', help='Save the overlay for the last frame')
    return p


if __name__ == '__main__':
    parser = _build_argparser()
    args = parser.parse_args()
    if args.image_folder and not args.lidar_folder:
        parser.error('--lidar_folder is required when --image_folder is used')
    try:
        batch_process(sequence_folder=args.sequence_folder,
                    image_folder=args.image_folder,
                    lidar_folder=args.lidar_folder,
                    calib_file=args.calib_file,
                    sample_step=max(1, args.sample),
                    show=not args.no_show,
                    save_last_overlay=args.save_last)
    except Exception as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)
