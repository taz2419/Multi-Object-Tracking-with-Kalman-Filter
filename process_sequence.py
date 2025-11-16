#!/usr/bin/env python3

"""
Process a single KITTI sequence, creating visualizations of LiDAR points projected onto images.
This script processes a single sequence from the KITTI dataset, handling both training and testing data.
"""

import os
import sys
from pathlib import Path
import argparse

import sys
import os
# Add the directory containing dataloading.py to Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Multi-Object-Tracking-with-Kalman-Filter'))
from dataloading import batch_process

def main():
    parser = argparse.ArgumentParser(description='Process a single KITTI sequence')
    
    # Required arguments
    parser.add_argument('--sequence_path', required=True,
                      help='Path to the sequence folder (e.g., /path/to/KITTI/training/0000)')
    
    # Optional arguments
    parser.add_argument('--output_dir', 
                      help='Directory to save visualizations. If not provided, saves in sequence folder')
    parser.add_argument('--calib_file',
                      help='Path to calibration file. If not provided, looks in standard KITTI location')
    parser.add_argument('--label_file',
                      help='Path to label file for training sequences')
    parser.add_argument('--no_show', action='store_true',
                      help='Do not display visualization windows')
    parser.add_argument('--sample_step', type=int, default=1,
                      help='Sample every Nth point for visualization (default: 1 = use all points)')
    parser.add_argument('--save_all', action='store_true',
                      help='Save visualization for every frame (default: save only last frame)')
    
    args = parser.parse_args()

    # Validate sequence path
    sequence_path = Path(args.sequence_path)
    if not sequence_path.exists():
        print(f"Error: Sequence path not found: {sequence_path}", file=sys.stderr)
        sys.exit(1)

    # Set up output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = sequence_path / 'visualizations'

    # Handle calibration file path
    if args.calib_file:
        calib_file = args.calib_file
    else:
        # Look in standard KITTI locations
        sequence_name = sequence_path.name
        possible_calib_paths = [
            sequence_path / 'calib' / f'{sequence_name}.txt',  # In sequence folder
            sequence_path.parent.parent / 'calib' / f'{sequence_name}.txt',  # In dataset calib folder
        ]
        calib_file = None
        for path in possible_calib_paths:
            if path.exists():
                calib_file = str(path)
                break
        if not calib_file:
            print("Error: Could not find calibration file. Please provide --calib_file", file=sys.stderr)
            sys.exit(1)

    # Process the sequence
    try:
        print(f"\nProcessing sequence: {sequence_path}")
        print(f"Calibration file: {calib_file}")
        if args.label_file:
            print(f"Label file: {args.label_file}")
        print(f"Output directory: {output_dir}")
        print(f"Sample step: {args.sample_step}")
        print(f"Save all frames: {args.save_all}")
        
        # For KITTI tracking dataset, construct image and velodyne paths
        image_folder = sequence_path
        sequence_base = os.path.basename(str(sequence_path))  # e.g., "0000"
        dataset_split = os.path.basename(os.path.dirname(os.path.dirname(str(sequence_path))))  # "training" or "testing"
        
        # Construct velodyne path using KITTI structure
        velodyne_folder = os.path.join('/media/taz/One Touch/KITTI/data_tracking_velodyne', dataset_split, 'velodyne', sequence_base)
        
        print(f"\nImage folder: {image_folder}")
        print(f"LiDAR folder: {velodyne_folder}")
        
        # Verify the path exists
        if not os.path.exists(velodyne_folder):
            raise ValueError(f"Could not find LiDAR data folder at: {velodyne_folder}")
        
        batch_process(
            image_folder=str(image_folder),
            lidar_folder=velodyne_folder,
            calib_file=calib_file,
            label_file=args.label_file,  # Pass through label file if provided
            sample_step=args.sample_step,
            show=not args.no_show,
            save_last_overlay=True,
            output_dir=str(output_dir) if args.save_all else None
        )
        print("\nProcessing complete!")
        
    except Exception as e:
        print(f"Error processing sequence: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()