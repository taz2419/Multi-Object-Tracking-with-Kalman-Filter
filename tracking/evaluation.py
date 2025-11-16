#!/usr/bin/env python3

"""
Evaluation metrics for tracking performance.
"""

import numpy as np
from scipy.spatial import distance

# Optional: motmetrics for canonical CLEAR-MOT evaluation. If not installed, functions
# will raise ImportError when called.
try:
    import motmetrics as mm
except Exception:
    mm = None

def compute_MOTA(tracks, ground_truth, threshold=0.5):
    """
    Compute CLEAR MOT metrics (MOTA - Multi-Object Tracking Accuracy).
    """
    total_gt = 0
    total_fp = 0
    total_fn = 0
    total_id_switches = 0
    
    prev_assignments = None
    
    for frame_idx in range(len(ground_truth)):
        gt_frame = ground_truth[frame_idx]
        track_frame = tracks[frame_idx]
        
        # Count ground truth objects
        total_gt += len(gt_frame)
        
        if len(track_frame) == 0:
            total_fn += len(gt_frame)
            continue
            
        if len(gt_frame) == 0:
            total_fp += len(track_frame)
            continue
            
        # Compute distance matrix
        dist_matrix = np.zeros((len(gt_frame), len(track_frame)))
        for i, gt in enumerate(gt_frame):
            for j, track in enumerate(track_frame):
                dist_matrix[i, j] = np.linalg.norm(gt['position'] - track['position'])
                
        # Find matches
        matches = []
        for i in range(len(gt_frame)):
            for j in range(len(track_frame)):
                if dist_matrix[i, j] < threshold:
                    matches.append((i, j))
                    
        # Count metrics
        total_fp += len(track_frame) - len(matches)
        total_fn += len(gt_frame) - len(matches)
        
        # Count ID switches
        if prev_assignments is not None:
            for gt_idx, track_idx in matches:
                if gt_idx in prev_assignments:
                    if prev_assignments[gt_idx] != track_idx:
                        total_id_switches += 1
                        
        # Update assignments
        prev_assignments = {gt_idx: track_idx for gt_idx, track_idx in matches}
        
    # Compute MOTA
    mota = 1 - (total_fp + total_fn + total_id_switches) / total_gt
    
    return {
        'MOTA': mota,
        'FP': total_fp,
        'FN': total_fn,
        'ID_switches': total_id_switches,
        'GT_objects': total_gt
    }

def compute_MOTP(tracks, ground_truth, threshold=0.5):
    """
    Compute CLEAR MOT metrics (MOTP - Multi-Object Tracking Precision).
    """
    total_distances = 0
    total_matches = 0
    
    for frame_idx in range(len(ground_truth)):
        gt_frame = ground_truth[frame_idx]
        track_frame = tracks[frame_idx]
        
        if len(track_frame) == 0 or len(gt_frame) == 0:
            continue
            
        # Compute distance matrix
        dist_matrix = np.zeros((len(gt_frame), len(track_frame)))
        for i, gt in enumerate(gt_frame):
            for j, track in enumerate(track_frame):
                dist_matrix[i, j] = np.linalg.norm(gt['position'] - track['position'])
                
        # Find matches
        matches = []
        for i in range(len(gt_frame)):
            for j in range(len(track_frame)):
                if dist_matrix[i, j] < threshold:
                    matches.append((i, j))
                    total_distances += dist_matrix[i, j]
                    
        total_matches += len(matches)
        
    # Compute MOTP
    motp = total_distances / total_matches if total_matches > 0 else float('inf')
    
    return {
        'MOTP': motp,
        'Total_matches': total_matches,
        'Average_distance': total_distances / total_matches if total_matches > 0 else float('inf')
    }


def compute_mot_with_motmetrics(tracks, ground_truth, distance_threshold=2.0):
    """
    Compute MOT metrics using motmetrics (canonical implementation).

    Args:
        tracks: list of per-frame tracked objects (each frame is a list of dicts with 'id' and 'position')
        ground_truth: list of per-frame ground-truth objects (each frame is a list of dicts with 'track_id' and 'position')
        distance_threshold: maximum euclidean distance (meters) to consider a match

    Returns:
        summary: dict containing motmetrics summary (mota, motp, id switches, etc.)
    """
    if mm is None:
        raise ImportError('motmetrics is required for compute_mot_with_motmetrics')

    acc = mm.MOTAccumulator(auto_id=True)

    n_frames = max(len(tracks), len(ground_truth))
    for fidx in range(n_frames):
        gt_frame = ground_truth[fidx] if fidx < len(ground_truth) else []
        tr_frame = tracks[fidx] if fidx < len(tracks) else []

        gt_ids = [int(g['track_id']) for g in gt_frame]
        gt_pos = np.array([g['position'] for g in gt_frame]) if gt_frame else np.zeros((0, 3))

        tr_ids = [int(t['id']) for t in tr_frame]
        tr_pos = np.array([t['position'] for t in tr_frame]) if tr_frame else np.zeros((0, 3))

        if gt_pos.size == 0 and tr_pos.size == 0:
            acc.update([], [], np.empty((0, 0)))
            continue

        # Compute euclidean distance matrix (gt x tr)
        if gt_pos.size == 0 or tr_pos.size == 0:
            dists = np.empty((gt_pos.shape[0], tr_pos.shape[0]))
        else:
            dists = distance.cdist(gt_pos, tr_pos)
            # Mark distances greater than threshold as invalid matches
            dists = dists.astype(float)
            dists[dists > float(distance_threshold)] = np.nan

        acc.update(gt_ids, tr_ids, dists)

    mh = mm.metrics.create()
    metrics = mm.metrics.motchallenge_metrics
    summary = mh.compute(acc, metrics=metrics, name='acc')

    # Convert pandas DataFrame row to dict and return
    try:
        row = summary.loc['acc'].to_dict()
    except Exception:
        # If compute returned different format, return full summary as string
        return {'summary': str(summary)}

    return row

def evaluate_trajectories(predicted_trajectories, ground_truth_trajectories, time_horizon=10):
    """
    Evaluate trajectory prediction accuracy.
    """
    ade_sum = 0.0  # Average Displacement Error
    fde_sum = 0.0  # Final Displacement Error
    total_trajectories = 0

    # predicted_trajectories: list of lists/arrays (T_pred x 3)
    # ground_truth_trajectories: list of lists/arrays (T_gt x 3) or dict mapping
    for pred_traj, gt_traj in zip(predicted_trajectories, ground_truth_trajectories):
        pred_arr = np.asarray(pred_traj)
        gt_arr = np.asarray(gt_traj)

        # If either is empty skip
        if pred_arr.size == 0 or gt_arr.size == 0:
            continue

        # Allow partial horizons: compare for the min available length
        L = min(pred_arr.shape[0], gt_arr.shape[0])
        if L <= 0:
            continue

        dists = np.linalg.norm(pred_arr[:L] - gt_arr[:L], axis=1)
        ade_sum += float(np.mean(dists))
        fde_sum += float(dists[-1])
        total_trajectories += 1

    average_ade = ade_sum / total_trajectories if total_trajectories > 0 else float('inf')
    average_fde = fde_sum / total_trajectories if total_trajectories > 0 else float('inf')

    return {
        'ADE': average_ade,
        'FDE': average_fde,
        'Total_trajectories': total_trajectories
    }