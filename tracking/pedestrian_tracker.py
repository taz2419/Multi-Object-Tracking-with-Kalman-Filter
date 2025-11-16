#!/usr/bin/env python3

"""
Pedestrian tracker using Kalman Filter for KITTI dataset.
"""

import numpy as np
import copy
from tracking.kalman_filter import KalmanFilter3D, MultiObjectTracker
from typing import List, Dict, Optional

class PedestrianTracker:
    """Track pedestrians using Kalman Filters with sensor fusion."""
    
    def __init__(self, dt: float = 0.1, process_noise: float = 1.0, 
                 measurement_noise: float = 1.0,
                 prediction_horizon_s: float = 5.0,
                 num_hypotheses: int = 5,
                 hypothesis_velocity_scale: float = 1.0,
                 prune_distance_thresh: float = 2.0):
        self.tracker = MultiObjectTracker(
            process_noise=process_noise,
            measurement_noise=measurement_noise,
            dt=dt,
            max_age=10,  # Max frames to keep track without detection
            min_hits=3,  # Min detections before track is established
            iou_threshold=2.0  # Distance threshold for track association (meters)
        )
        self.track_history = {}  # Store historical positions for each track ID
        # Prediction horizon in seconds for future path
        # Can be configured at construction (default 5.0s)
        self.prediction_horizon_s = float(prediction_horizon_s)
        # Multi-hypothesis sampling parameters
        self.num_hypotheses = int(num_hypotheses)
        self.hypothesis_velocity_scale = float(hypothesis_velocity_scale)
        # Prune hypotheses whose predicted pos at t=0 deviates from updated pose by > thresh (meters)
        self.prune_distance_thresh = float(prune_distance_thresh)
        
    def update(self, tracked_objects: List[object]) -> List[Dict]:
        """Update tracks with new detections."""
        # Filter for pedestrians only
        pedestrians = [obj for obj in tracked_objects 
                      if obj.obj_type in ['Pedestrian', 'Person_sitting']]
        
        # Extract 3D positions from detections
        detections = []
        for ped in pedestrians:
            # Get 3D position in camera coordinates
            pos = np.array(ped.location, dtype=np.float32)
            detections.append(pos)
            
        # Update tracker with new detections
        if detections:
            detections = np.stack(detections)
            self.tracker.update(detections)
        else:
            # Update without detections
            self.tracker.update([])
        
        # Get current tracks and update history
        active_tracks = self.tracker.get_active_tracks()
        for track in active_tracks:
            track_id = track['id']
            if track_id not in self.track_history:
                self.track_history[track_id] = []
            # Store the position history
            self.track_history[track_id].append(track['position'])
            # Add history to track data
            track['history'] = self.track_history[track_id]
            # Attach future predictions using constant-velocity model from Kalman filter
            try:
                # Find the corresponding KalmanFilter instance
                track_idx = self.tracker.track_ids.index(track_id)
                kf = self.tracker.tracks[track_idx]
                # Compute number of steps from horizon and tracker dt
                dt = getattr(self.tracker, 'dt', 0.1)
                steps = max(1, int(self.prediction_horizon_s / float(dt)))
                # Use a deepcopy of the Kalman filter to propagate predictions
                kf_copy = copy.deepcopy(kf)
                preds = []
                for _s in range(steps):
                    kf_copy.predict()
                    pos = kf_copy.get_position()
                    preds.append(tuple(pos.tolist()))

                track['predictions'] = preds

                # Multi-hypothesis: sample velocities from velocity covariance and generate N trajectories
                try:
                    vel_mean = kf.get_velocity()
                    P_vel = kf.P[3:6, 3:6]
                    # Ensure covariance is symmetric positive semi-def
                    P_vel = 0.5 * (P_vel + P_vel.T)
                    hyp_list = []
                    for h in range(self.num_hypotheses):
                        try:
                            sampled_vel = np.random.multivariate_normal(vel_mean, P_vel * self.hypothesis_velocity_scale)
                        except Exception:
                            sampled_vel = vel_mean.copy()
                        # Build hypothesis trajectory using CV model from current position
                        hyp = []
                        curr_pos = np.array(track['position'], dtype=np.float32)
                        for k in range(1, steps+1):
                            t = k * dt
                            hyp_pos = curr_pos + sampled_vel * t
                            hyp.append(tuple(hyp_pos.tolist()))
                        hyp_list.append(hyp)
                    track['hypotheses'] = hyp_list
                except Exception:
                    track['hypotheses'] = []

                # Prune unlikely hypotheses based on updated measured pose
                if 'hypotheses' in track and track['hypotheses']:
                    pruned = []
                    measured_pos = np.array(track['position'], dtype=np.float32)
                    for hyp in track['hypotheses']:
                        try:
                            first_pred = np.array(hyp[0], dtype=np.float32)
                            if np.linalg.norm(first_pred - measured_pos) <= self.prune_distance_thresh:
                                pruned.append(hyp)
                        except Exception:
                            continue
                    track['hypotheses'] = pruned
            except Exception:
                track['predictions'] = []
            
        return active_tracks
        
    def get_predictions(self, steps: int = 10) -> List[Dict]:
        """Get trajectory predictions for tracked pedestrians."""
        active_tracks = self.tracker.get_active_tracks()
        predictions = []
        
        for track in active_tracks:
            # Get current Kalman filter for this track
            track_id = track['id']
            track_idx = self.tracker.track_ids.index(track_id)
            kf = self.tracker.tracks[track_idx]
            
            # Predict future trajectory
            trajectory = kf.predict_trajectory(steps)
            
            predictions.append({
                'track_id': track_id,
                'current_position': track['position'],
                'current_velocity': track['velocity'],
                'predicted_trajectory': trajectory
            })
            
        return predictions