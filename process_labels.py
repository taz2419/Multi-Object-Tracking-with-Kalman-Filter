#!/usr/bin/env python3

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

# Add the module path
ROOT = os.getcwd()
MODULE_DIR = os.path.join(ROOT, 'Multi-Object-Tracking-with-Kalman-Filter')
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from dataloading import load_tracking_labels, TrackedObject

class SequenceStats:
    """Container for sequence statistics."""
    def __init__(self):
        self.total_frames = 0
        self.total_objects = 0
        self.objects_by_type = {}
        self.objects_by_frame = {}
        self.truncation_values = []
        self.occlusion_values = []
        self.alpha_values = []
        self.dimensions = {'h': [], 'w': [], 'l': []}
        self.locations = {'x': [], 'y': [], 'z': []}
        
    def add_object(self, obj: TrackedObject, frame_id: int):
        """Add an object's data to statistics."""
        self.total_objects += 1
        self.objects_by_type[obj.obj_type] = self.objects_by_type.get(obj.obj_type, 0) + 1
        self.objects_by_frame[frame_id] = self.objects_by_frame.get(frame_id, 0) + 1
        
        # Track measurements
        self.truncation_values.append(obj.truncated)
        self.occlusion_values.append(obj.occluded)
        self.alpha_values.append(obj.alpha)
        
        h, w, l = obj.dimensions
        self.dimensions['h'].append(h)
        self.dimensions['w'].append(w)
        self.dimensions['l'].append(l)
        
        x, y, z = obj.location
        self.locations['x'].append(x)
        self.locations['y'].append(y)
        self.locations['z'].append(z)
        
    def compute_averages(self):
        """Compute average values for measurements."""
        self.avg_truncation = np.mean(self.truncation_values) if self.truncation_values else 0
        self.avg_occlusion = np.mean(self.occlusion_values) if self.occlusion_values else 0
        self.avg_alpha = np.mean(self.alpha_values) if self.alpha_values else 0
        
        for key in ['h', 'w', 'l']:
            values = self.dimensions[key]
            self.dimensions[f'avg_{key}'] = np.mean(values) if values else 0
            
        for key in ['x', 'y', 'z']:
            values = self.locations[key]
            self.locations[f'avg_{key}'] = np.mean(values) if values else 0
            
    def print_summary(self, sequence: str):
        """Print statistics summary."""
        print(f"\nSequence {sequence} Statistics:")
        print(f"Total frames: {self.total_frames}")
        print(f"Total objects: {self.total_objects}")
        print(f"Average objects per frame: {self.total_objects/max(1, self.total_frames):.2f}")
        
        print("\nObject types:")
        for obj_type, count in self.objects_by_type.items():
            print(f"  {obj_type}: {count} ({count/self.total_objects*100:.1f}%)")
            
        print(f"\nAverages:")
        print(f"  Truncation: {self.avg_truncation:.3f}")
        print(f"  Occlusion: {self.avg_occlusion:.3f}")
        print(f"  Alpha: {self.avg_alpha:.3f}")
        print(f"  Dimensions (h,w,l): ({self.dimensions['avg_h']:.2f}, "
              f"{self.dimensions['avg_w']:.2f}, {self.dimensions['avg_l']:.2f})")
        print(f"  Location (x,y,z): ({self.locations['avg_x']:.2f}, "
              f"{self.locations['avg_y']:.2f}, {self.locations['avg_z']:.2f})")

def process_sequence_labels(base_dir: str, sequence: str, save_output: bool = True) -> Optional[Tuple[SequenceStats, List[TrackedObject]]]:
    """Process tracking labels for a sequence from the training set.
    
    Args:
        base_dir: Base directory containing KITTI tracking dataset
        sequence: Sequence number (e.g., '0000')
        save_output: Whether to save statistics to disk
        
    Returns:
        Tuple of (statistics object, list of tracked objects) or None if processing fails
    """
    try:
        # Construct label path
        label_dir = os.path.join(base_dir, 'data_tracking_label_2/training/label_02')
        if not os.path.exists(label_dir):
            raise FileNotFoundError(f"Label directory not found: {label_dir}")
            
        # Ensure sequence is 4 digits
        sequence = sequence.zfill(4)
        label_file = os.path.join(label_dir, f'{sequence}.txt')
        
        if not os.path.exists(label_file):
            raise FileNotFoundError(f"Label file not found: {label_file}")
        
        print(f"\nProcessing labels for sequence {sequence}")
        
        # Initialize statistics
        stats = SequenceStats()
        all_objects = []
        
        # First pass: determine number of frames
        max_frame = -1
        with open(label_file, 'r') as f:
            for line in f:
                try:
                    frame_id = int(line.strip().split()[0])
                    max_frame = max(max_frame, frame_id)
                except (ValueError, IndexError):
                    continue
                    
        stats.total_frames = max_frame + 1
        print(f"Found {stats.total_frames} frames")
        
        # Second pass: process objects frame by frame
        print("Processing objects...")
        for frame_id in range(stats.total_frames):
            if frame_id % 100 == 0:
                print(f"Processing frame {frame_id}/{stats.total_frames}", end='\r')
                
            objects = load_tracking_labels(label_file, frame_id=frame_id)
            
            for obj in objects:
                stats.add_object(obj, frame_id)
                all_objects.append(obj)
                
        print("\nComputing statistics...")
        stats.compute_averages()
        stats.print_summary(sequence)
        
        # Save results if requested
        if save_output:
            output_dir = os.path.join(ROOT, 'label_analysis')
            os.makedirs(output_dir, exist_ok=True)
            
            # Save statistics to NPZ file
            stats_dict = {
                'total_frames': stats.total_frames,
                'total_objects': stats.total_objects,
                'objects_by_type': stats.objects_by_type,
                'objects_by_frame': stats.objects_by_frame,
                'avg_truncation': stats.avg_truncation,
                'avg_occlusion': stats.avg_occlusion,
                'avg_alpha': stats.avg_alpha,
                'avg_dimensions': {k: stats.dimensions[f'avg_{k}'] for k in ['h','w','l']},
                'avg_location': {k: stats.locations[f'avg_{k}'] for k in ['x','y','z']}
            }
            
            np.savez(
                os.path.join(output_dir, f'sequence_{sequence}_stats.npz'),
                **stats_dict
            )
            print(f"\nStatistics saved to: {output_dir}")
            
        return stats, all_objects
        
    except Exception as e:
        print(f"Error processing labels for sequence {sequence}: {e}", file=sys.stderr)
        return None

def main():
    if len(sys.argv) < 3:
        print("Usage: python process_labels.py <kitti_base_dir> <sequence>")
        print("Example: python process_labels.py /path/to/kitti 0000")
        return 1
        
    base_dir = sys.argv[1]
    sequence = sys.argv[2]
    
    # Process labels (training set only)
    result = process_sequence_labels(base_dir, sequence)
    
    return 0 if result is not None else 1

if __name__ == '__main__':
    sys.exit(main())