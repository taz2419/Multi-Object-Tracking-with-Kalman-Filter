#!/usr/bin/env python3

"""Process all sequences in the KITTI tracking dataset."""

import os
import sys
from pathlib import Path
from tqdm import tqdm

# Add module path
ROOT = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.join(ROOT, 'Multi-Object-Tracking-with-Kalman-Filter')
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from dataloading import batch_process

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Process sequences in KITTI tracking dataset')
    
    parser.add_argument('--base_dir', required=True, help='Base directory of KITTI tracking dataset')
    parser.add_argument('--split', default='testing', choices=['training', 'testing'], 
                       help='Dataset split to process')
    parser.add_argument('--sequences', help='Specific sequences to process (e.g., "0,2,5" or "0-5" or "0,2-5")')
    parser.add_argument('--frame_step', type=int, default=1,
                       help='Process every Nth frame (default: 1 = all frames)')
    parser.add_argument('--sample', type=int, default=1,
                       help='Subsample points when visualizing (default: 1 = use all points)')
    parser.add_argument('--no_show', action='store_true',
                       help='Do not show visualization window')
    parser.add_argument('--save_all', action='store_true',
                       help='Save overlay for all processed frames (not just the last one)')
    parser.add_argument('--output_dir', default='/media/taz/One Touch/project2_3dperception/Overlays',
                       help='Directory to save the output visualizations')
    
    args = parser.parse_args()
    
    # Parse sequence selection
    selected_sequences = None
    if args.sequences:
        selected_sequences = set()
        for part in args.sequences.split(','):
            if '-' in part:
                start, end = map(int, part.split('-'))
                selected_sequences.update(range(start, end + 1))
            else:
                selected_sequences.add(int(part))
    
    # Construct paths
    base = Path(args.base_dir)
    calib_dir = base / f'data_tracking_calib/{args.split}/calib'
    image_base = base / f'data_tracking_image_2/{args.split}/image_02'
    lidar_base = base / f'data_tracking_velodyne/{args.split}/velodyne'
    label_base = base / f'data_tracking_label_2/{args.split}/label_02'
    
    # Get all sequence numbers (folders like 0000, 0001, etc.)
    sequences = sorted(int(d.name) for d in image_base.iterdir() if d.is_dir())
    
    if selected_sequences is not None:
        sequences = [s for s in sequences if s in selected_sequences]
        if not sequences:
            print('Error: No valid sequences found from selection:', args.sequences)
            return 1
    
    print(f'Found {len(sequences)} sequences to process in {image_base}')
    
    for seq_num in sequences:
        seq_str = f'{seq_num:04d}'
        print(f'\nProcessing sequence {seq_str}...')
        
        image_dir = image_base / seq_str
        lidar_dir = lidar_base / seq_str
        calib_file = calib_dir / f'{seq_str}.txt'
        
        if not all(p.exists() for p in [image_dir, lidar_dir, calib_file]):
            print(f'Warning: Missing data for sequence {seq_str}, skipping...')
            continue
        
        try:
            # Get list of all frame files
            image_files = sorted([f.name for f in image_dir.iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg')])
            if not image_files:
                print(f'No image files found in {image_dir}')
                continue
            
            # Process frames with step
            frames_to_process = image_files[::args.frame_step]
            print(f'Processing {len(frames_to_process)} frames from sequence {seq_str} (step={args.frame_step})')
            
            # Print calibration info for verification
            print(f'Loading calibration from: {calib_file}')
            
            # Handle labels (only available for training split)
            label_file = None
            if args.split == 'training':
                label_file = label_base / f'{seq_str}.txt'
                if not label_file.exists():
                    print(f'Warning: Label file not found for training sequence {seq_str}')
            
            # Create output directory structure
            output_dir = Path(args.output_dir) / args.split / seq_str
            output_dir.mkdir(parents=True, exist_ok=True)
            
            batch_process(
                image_folder=str(image_dir),
                lidar_folder=str(lidar_dir),
                calib_file=str(calib_file),
                label_file=str(label_file) if label_file and label_file.exists() else None,
                sample_step=args.sample,
                show=not args.no_show,
                save_last_overlay=args.save_all,  # Save all frames if requested
                output_dir=str(output_dir)
            )
            print(f'Successfully processed sequence {seq_str}')
            
        except KeyboardInterrupt:
            print('\nInterrupted by user, stopping...')
            return 1
            
        except Exception as e:
            print(f'Error processing sequence {seq_str}: {e}')
            continue
    
    return 0

if __name__ == '__main__':
    sys.exit(main())