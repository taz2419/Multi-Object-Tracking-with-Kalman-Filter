#!/usr/bin/env python3

"""
Visualization utilities for tracking and trajectory prediction.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def draw_tracks_2d(image, tracks, color_map=None, show_trajectories=True, trajectory_length=10, track_history=None):
    """
    Draw tracking results on 2D image.
    
    Args:
        image: Input image
        tracks: List of track dictionaries with position and trajectory
        color_map: Dictionary mapping track IDs to colors
        show_trajectories: Whether to draw predicted trajectories
        trajectory_length: Number of future steps to visualize
        track_history: Dictionary mapping track IDs to list of historical positions
    """
    vis_img = image.copy()
    
    if color_map is None:
        color_map = {}
        
    if track_history is None:
        track_history = {}
        
    for track in tracks:
        track_id = track['id']
        position = track['position'][:2]  # Only x,y coordinates
        
        # Get color for this track
        if track_id not in color_map:
            color_map[track_id] = tuple(np.random.randint(0, 255, 3).tolist())
        color = color_map[track_id]
        
        # Update track history
        pos = tuple(map(int, position))
        if track_id not in track_history:
            track_history[track_id] = []
        track_history[track_id].append(pos)
        
        # Draw historical path with purple line
        if len(track_history[track_id]) > 1:
            path_points = np.array(track_history[track_id], dtype=np.int32)
            cv2.polylines(vis_img, [path_points], False, (128, 0, 128), 3)  # Purple line
            
        # Draw current position
        cv2.circle(vis_img, pos, 5, color, -1)
        cv2.putText(vis_img, f"ID: {track_id}", 
                    (pos[0]+10, pos[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw predicted trajectory
        if show_trajectories and 'trajectory' in track:
            trajectory = track['trajectory'][:trajectory_length, :2]  # Only x,y coordinates
            points = trajectory.astype(np.int32)
            for i in range(len(points)-1):
                cv2.line(vis_img, 
                        tuple(points[i]), 
                        tuple(points[i+1]),
                        color, 2)
                
    return vis_img

def visualize_3d_tracks(tracks, ground_truth=None, show_trajectories=True):
    """
    Create 3D visualization of tracks and ground truth.
    
    Args:
        tracks: List of track dictionaries with position and trajectory
        ground_truth: Optional ground truth tracks for comparison
        show_trajectories: Whether to show predicted trajectories
    """
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot tracks
    for track in tracks:
        position = track['position']
        ax.scatter(position[0], position[1], position[2], 
                  c='b', marker='o', label=f'Track {track["id"]}')
        
        if show_trajectories and 'trajectory' in track:
            trajectory = track['trajectory']
            ax.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2], 
                   'b--', alpha=0.5)
    
    # Plot ground truth if available
    if ground_truth is not None:
        for gt in ground_truth:
            position = gt['position']
            ax.scatter(position[0], position[1], position[2], 
                      c='r', marker='x', label='Ground Truth')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.legend()
    
    plt.show()
    
def plot_trajectory_comparison(predicted_trajectories, ground_truth_trajectories):
    """
    Plot comparison between predicted and ground truth trajectories.
    
    Args:
        predicted_trajectories: List of predicted trajectories
        ground_truth_trajectories: List of ground truth trajectories
    """
    fig = plt.figure(figsize=(15, 5))
    
    # Plot X-Y view
    ax1 = fig.add_subplot(131)
    for pred, gt in zip(predicted_trajectories, ground_truth_trajectories):
        ax1.plot(pred[:, 0], pred[:, 1], 'b--', label='Predicted')
        ax1.plot(gt[:, 0], gt[:, 1], 'r-', label='Ground Truth')
    ax1.set_title('X-Y View')
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    
    # Plot X-Z view
    ax2 = fig.add_subplot(132)
    for pred, gt in zip(predicted_trajectories, ground_truth_trajectories):
        ax2.plot(pred[:, 0], pred[:, 2], 'b--')
        ax2.plot(gt[:, 0], gt[:, 2], 'r-')
    ax2.set_title('X-Z View')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Z')
    
    # Plot Y-Z view
    ax3 = fig.add_subplot(133)
    for pred, gt in zip(predicted_trajectories, ground_truth_trajectories):
        ax3.plot(pred[:, 1], pred[:, 2], 'b--')
        ax3.plot(gt[:, 1], gt[:, 2], 'r-')
    ax3.set_title('Y-Z View')
    ax3.set_xlabel('Y')
    ax3.set_ylabel('Z')
    
    plt.legend()
    plt.tight_layout()
    plt.show()
    
def plot_evaluation_metrics(metrics_over_time):
    """
    Plot tracking metrics over time.
    
    Args:
        metrics_over_time: Dictionary of metric lists over time
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    # Plot MOTA and MOTP
    ax1.plot(metrics_over_time['MOTA'], label='MOTA')
    ax1.plot(metrics_over_time['MOTP'], label='MOTP')
    ax1.set_title('Tracking Accuracy and Precision')
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Score')
    ax1.legend()
    
    # Plot errors
    ax2.plot(metrics_over_time['FP'], label='False Positives')
    ax2.plot(metrics_over_time['FN'], label='False Negatives')
    ax2.plot(metrics_over_time['ID_switches'], label='ID Switches')
    ax2.set_title('Tracking Errors')
    ax2.set_xlabel('Frame')
    ax2.set_ylabel('Count')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()