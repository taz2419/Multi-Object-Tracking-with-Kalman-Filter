#!/usr/bin/env python3

import os
import sys
from pathlib import Path
from typing import Dict, Optional
import numpy as np

# Add the module path
ROOT = os.getcwd()
MODULE_DIR = os.path.join(ROOT, 'Multi-Object-Tracking-with-Kalman-Filter')
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from dataloading import load_calib

def process_sequence_calibration(base_dir: str, sequence: str, split: str = 'training', 
                               save_output: bool = True) -> Optional[Dict]:
    """Process and validate calibration data for a sequence.
    
    Args:
        base_dir: Base directory containing KITTI tracking dataset
        sequence: Sequence number (e.g., '0000')
        split: Dataset split ('training' or 'testing')
        save_output: Whether to save calibration data to disk
        
    Returns:
        Dict containing calibration matrices or None if validation fails
    """
    try:
        # Construct calibration path
        calib_dir = os.path.join(base_dir, f'data_tracking_calib/{split}/calib')
        if not os.path.exists(calib_dir):
            raise FileNotFoundError(f"Calibration directory not found: {calib_dir}")
            
        # Ensure sequence is 4 digits
        sequence = sequence.zfill(4)
        calib_file = os.path.join(calib_dir, f'{sequence}.txt')
        
        if not os.path.exists(calib_file):
            raise FileNotFoundError(f"Calibration file not found: {calib_file}")
        
        print(f"\nProcessing calibration for sequence {sequence}")
        calib = load_calib(calib_file)
        
        # Verify required matrices
        required = ['P2', 'Tr_velo_cam', 'R_rect']
        missing = [key for key in required if key not in calib]
        
        if missing:
            print(f"Warning: Missing required matrices: {', '.join(missing)}")
            return None
            
        # Print matrix information
        print("\nCalibration matrices:")
        for key, mat in calib.items():
            print(f"{key}: shape={mat.shape}, dtype={mat.dtype}")
            if np.any(~np.isfinite(mat)):
                print(f"Warning: Non-finite values found in {key}")
            
        # Save calibration if requested
        if save_output:
            output_dir = os.path.join(ROOT, 'calibration_data', split)
            os.makedirs(output_dir, exist_ok=True)
            
            out_file = os.path.join(output_dir, f'sequence_{sequence}_calib.npz')
            np.savez(out_file, **calib)
            print(f"\nCalibration data saved to: {out_file}")
            
        return calib
        
    except Exception as e:
        print(f"Error processing calibration for sequence {sequence}: {e}", file=sys.stderr)
        return None

def main():
    if len(sys.argv) < 3:
        print("Usage: python process_calibration.py <kitti_base_dir> <sequence> [split]")
        print("Example: python process_calibration.py /path/to/kitti 0000 training")
        return 1
        
    base_dir = sys.argv[1]
    sequence = sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else 'training'
    
    if split not in ['training', 'testing']:
        print(f"Invalid split: {split}. Must be 'training' or 'testing'")
        return 1
    
    # Process calibration
    calib = process_sequence_calibration(base_dir, sequence, split)
    
    return 0 if calib is not None else 1

if __name__ == '__main__':
    sys.exit(main())