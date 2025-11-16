#!/usr/bin/env python3

"""
Kalman Filter implementation for 3D object tracking using sensor fusion.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

class KalmanFilter3D:
    """
    Kalman Filter for 3D object tracking with sensor fusion.
    State vector: [x, y, z, vx, vy, vz]
    """
    def __init__(self, initial_state, process_noise=1.0, measurement_noise=1.0, dt=0.1):
        # State dimension: [x, y, z, vx, vy, vz]
        self.state_dim = 6
        self.measurement_dim = 3  # [x, y, z] measurements
        self.dt = dt
        
        # Initialize state
        self.state = np.zeros(self.state_dim)
        self.state[:3] = initial_state[:3]  # Position
        if len(initial_state) > 3:
            self.state[3:] = initial_state[3:]  # Velocity if provided
        
        # State transition matrix (constant velocity model)
        self.F = np.eye(self.state_dim)
        self.F[:3, 3:] = np.eye(3) * dt
        
        # Measurement matrix (we only measure position)
        self.H = np.zeros((self.measurement_dim, self.state_dim))
        self.H[:3, :3] = np.eye(3)
        
        # Process noise covariance
        self.Q = np.eye(self.state_dim) * process_noise
        self.Q[3:, 3:] *= dt  # Velocity uncertainty grows with time
        
        # Measurement noise covariance
        self.R = np.eye(self.measurement_dim) * measurement_noise
        
        # State covariance matrix
        self.P = np.eye(self.state_dim)
        self.P[:3, :3] *= 0.1  # Initial position uncertainty
        self.P[3:, 3:] *= 1.0  # Initial velocity uncertainty
        
    def predict(self):
        """Predict step of Kalman filter."""
        # Update state estimate
        self.state = self.F @ self.state
        
        # Update covariance estimate
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        return self.state
    
    def update(self, measurement):
        """Update step of Kalman filter using measurement."""
        # Skip update if measurement is None
        if measurement is None:
            return self.state
            
        # Calculate Kalman gain
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state estimate
        y = measurement - (self.H @ self.state)  # Innovation
        self.state = self.state + (K @ y)
        
        # Update covariance estimate
        I = np.eye(self.state_dim)
        self.P = (I - K @ self.H) @ self.P
        
        return self.state
    
    def get_state(self):
        """Return current state estimate."""
        return self.state.copy()
    
    def get_position(self):
        """Return current position estimate."""
        return self.state[:3]
    
    def get_velocity(self):
        """Return current velocity estimate."""
        return self.state[3:]
    
    def predict_trajectory(self, steps=10):
        """Predict future trajectory for given number of steps."""
        trajectory = np.zeros((steps, 3))
        current_state = self.state.copy()
        
        for i in range(steps):
            # Propagate state forward
            current_state = self.F @ current_state
            trajectory[i] = current_state[:3]
            
        return trajectory


class MultiObjectTracker:
    """
    Multi-object tracker using Kalman Filters and Hungarian algorithm for data association.
    """
    def __init__(self, process_noise=1.0, measurement_noise=1.0, dt=0.1, 
                 max_age=5, min_hits=3, iou_threshold=0.3):
        self.tracks = []  # List of KalmanFilter3D objects
        self.track_ids = []  # Track IDs for each filter
        self.track_ages = []  # Age of each track
        self.track_hits = []  # Number of hits for each track
        self.next_id = 0
        
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.dt = dt
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
    def update(self, detections):
        """
        Update all tracks with new detections.
        detections: list of [x, y, z] positions
        """
        if not self.tracks:
            # Initialize tracks for all detections
            for det in detections:
                self._initialize_track(det)
            return
            
        # Predict new locations of all tracks
        predicted_states = np.array([t.predict() for t in self.tracks])
        
        if len(detections) > 0:
            # Calculate cost matrix for assignment
            cost_matrix = np.zeros((len(self.tracks), len(detections)))
            for i, track in enumerate(self.tracks):
                for j, det in enumerate(detections):
                    cost_matrix[i, j] = np.linalg.norm(track.get_position() - det)
            
            # Solve assignment problem
            track_indices, det_indices = linear_sum_assignment(cost_matrix)
            
            # Update matched tracks
            for track_idx, det_idx in zip(track_indices, det_indices):
                if cost_matrix[track_idx, det_idx] < self.iou_threshold:
                    self.tracks[track_idx].update(detections[det_idx])
                    self.track_hits[track_idx] += 1
                    self.track_ages[track_idx] = 0
            
            # Initialize new tracks for unmatched detections
            unmatched_dets = set(range(len(detections))) - set(det_indices)
            for det_idx in unmatched_dets:
                self._initialize_track(detections[det_idx])
        
        # Update track ages and remove old tracks
        self._update_track_ages()
        
    def _initialize_track(self, initial_state):
        """Initialize a new track."""
        kf = KalmanFilter3D(initial_state, 
                           self.process_noise,
                           self.measurement_noise,
                           self.dt)
        self.tracks.append(kf)
        self.track_ids.append(self.next_id)
        self.track_ages.append(0)
        self.track_hits.append(1)
        self.next_id += 1
        
    def _update_track_ages(self):
        """Update track ages and remove old tracks."""
        # Increment age for all tracks
        self.track_ages = [age + 1 for age in self.track_ages]
        
        # Remove old tracks
        keep_indices = []
        for i, (age, hits) in enumerate(zip(self.track_ages, self.track_hits)):
            if age < self.max_age or hits >= self.min_hits:
                keep_indices.append(i)
                
        self.tracks = [self.tracks[i] for i in keep_indices]
        self.track_ids = [self.track_ids[i] for i in keep_indices]
        self.track_ages = [self.track_ages[i] for i in keep_indices]
        self.track_hits = [self.track_hits[i] for i in keep_indices]
        
    def get_active_tracks(self):
        """Return list of active tracks."""
        active_tracks = []
        for track, track_id, hits in zip(self.tracks, self.track_ids, self.track_hits):
            if hits >= self.min_hits:
                active_tracks.append({
                    'id': track_id,
                    'state': track.get_state(),
                    'position': track.get_position(),
                    'velocity': track.get_velocity(),
                    'trajectory': track.predict_trajectory()
                })
        return active_tracks