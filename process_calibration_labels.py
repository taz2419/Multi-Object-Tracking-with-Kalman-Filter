#!/usr/bin/env python3

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from tqdm import tqdm

# Add the module path
ROOT = os.getcwd()
MODULE_DIR = os.path.join(ROOT, 'Multi-Object-Tracking-with-Kalman-Filter')
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from dataloading import load_calib, load_tracking_labels, TrackedObject

def process_sequence_calibration(base_dir: str, sequence: str, split: str = 'training') -> Dict:
    """Process calibration for a sequence.
    
    Args:
        base_dir: Base directory containing KITTI tracking dataset
        sequence: Sequence number (e.g., '0000')
        split: Dataset split ('training' or 'testing')
        
    Returns:
        Dict containing calibration matrices
    """
    # Construct calibration path
    calib_dir = os.path.join(base_dir, f'data_tracking_calib/{split}/calib')
    calib_file = os.path.join(calib_dir, f'{sequence}.txt')
    
    if not os.path.exists(calib_file):
        raise FileNotFoundError(f"Calibration file not found: {calib_file}")
    
    print(f"\nProcessing calibration for sequence {sequence}")
    calib = load_calib(calib_file)
    
    # Verify required matrices
    required = ['P2', 'Tr_velo_cam', 'R_rect']
    for key in required:
        if key not in calib:
            print(f"Warning: Required matrix {key} not found in calibration")
        else:
            print(f"{key} shape: {calib[key].shape}")
            
    return calib

def analyze_sequence_labels(base_dir: str, sequence: str, split: str = 'training') -> Tuple[Dict, List[TrackedObject]]:
    """Analyze tracking labels for a sequence.
    
    Args:
        base_dir: Base directory containing KITTI tracking dataset
        sequence: Sequence number (e.g., '0000')
        split: Dataset split ('training' or 'testing')
        
    Returns:
        Tuple of (statistics dict, list of all tracked objects)
    """
    # Construct label path
    label_dir = os.path.join(base_dir, f'data_tracking_label_2/{split}/label_02')
    label_file = os.path.join(label_dir, f'{sequence}.txt')
    
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"Label file not found: {label_file}")
    
    print(f"\nProcessing labels for sequence {sequence}")
    
    # Collect statistics
    stats = {
        'total_frames': 0,
        'total_objects': 0,
        'objects_by_type': {},
        'objects_by_frame': {},
        'avg_truncation': [],
        'avg_occlusion': [],
        'avg_alpha': [],
        'avg_dimensions': {'h': [], 'w': [], 'l': []},
        'avg_location': {'x': [], 'y': [], 'z': []}
    }
    
    all_objects = []
    
    # Process frame by frame
    frame_objects = {}
    max_frame = -1
    
    print("Reading labels...")
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:  # Minimum fields required
                continue
                
            frame_id = int(parts[0])
            max_frame = max(max_frame, frame_id)
            
            # Load objects for this frame
            frame_objects[frame_id] = load_tracking_labels(label_file, frame_id=frame_id)
    
    print(f"Processing {max_frame + 1} frames...")
    
    # Process each frame's objects
    for frame_id in tqdm(range(max_frame + 1)):
        objects = frame_objects.get(frame_id, [])
        stats['objects_by_frame'][frame_id] = len(objects)
        
        for obj in objects:
            stats['total_objects'] += 1
            stats['objects_by_type'][obj.obj_type] = stats['objects_by_type'].get(obj.obj_type, 0) + 1
            
            # Track averages
            stats['avg_truncation'].append(obj.truncated)
            stats['avg_occlusion'].append(obj.occluded)
            stats['avg_alpha'].append(obj.alpha)
            
            h, w, l = obj.dimensions
            stats['avg_dimensions']['h'].append(h)
            stats['avg_dimensions']['w'].append(w)
            stats['avg_dimensions']['l'].append(l)
            
            x, y, z = obj.location
            stats['avg_location']['x'].append(x)
            stats['avg_location']['y'].append(y)
            stats['avg_location']['z'].append(z)
            
            all_objects.append(obj)
    
    # Compute final statistics
    stats['total_frames'] = max_frame + 1
    stats['avg_objects_per_frame'] = stats['total_objects'] / stats['total_frames']
    
    # Convert lists to averages
    stats['avg_truncation'] = np.mean(stats['avg_truncation'])
    stats['avg_occlusion'] = np.mean(stats['avg_occlusion'])
    stats['avg_alpha'] = np.mean(stats['avg_alpha'])
    
    for key in ['h', 'w', 'l']:
        stats['avg_dimensions'][key] = np.mean(stats['avg_dimensions'][key])
    for key in ['x', 'y', 'z']:
        stats['avg_location'][key] = np.mean(stats['avg_location'][key])
    
    # Print summary
    print(f"\nSequence {sequence} Statistics:")
    print(f"Total frames: {stats['total_frames']}")
    print(f"Total objects: {stats['total_objects']}")
    print(f"Average objects per frame: {stats['avg_objects_per_frame']:.2f}")
    print("\nObject types:")
    for obj_type, count in stats['objects_by_type'].items():
        print(f"  {obj_type}: {count}")
    print(f"\nAverage dimensions (h,w,l): ({stats['avg_dimensions']['h']:.2f}, "
          f"{stats['avg_dimensions']['w']:.2f}, {stats['avg_dimensions']['l']:.2f})")
    print(f"Average location (x,y,z): ({stats['avg_location']['x']:.2f}, "
          f"{stats['avg_location']['y']:.2f}, {stats['avg_location']['z']:.2f})")
    
    return stats, all_objects

def main():
    if len(sys.argv) < 3:
        print("Usage: python process_calibration_labels.py <kitti_base_dir> <sequence>")
        print("Example: python process_calibration_labels.py /path/to/kitti 0000")
        return 1
        
    base_dir = sys.argv[1]
    sequence = sys.argv[2]
    
    try:
        # Process calibration
        calib = process_sequence_calibration(base_dir, sequence)
        
        # Process labels
        stats, objects = analyze_sequence_labels(base_dir, sequence)
        
        # Save statistics
        output_dir = os.path.join(ROOT, 'sequence_analysis')
        os.makedirs(output_dir, exist_ok=True)
        
        np.save(os.path.join(output_dir, f'sequence_{sequence}_calib.npy'), calib)
        np.save(os.path.join(output_dir, f'sequence_{sequence}_stats.npy'), stats)
        
        print(f"\nResults saved to {output_dir}")
        return 0
        
    except Exception as e:
        print(f"Error processing sequence: {e}", file=sys.stderr)
        return 1

if __name__ == '__main__':
    sys.exit(main())