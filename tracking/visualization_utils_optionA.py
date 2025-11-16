#!/usr/bin/env python3

"""
Additional visualization utilities for tracking visualization.

This copy implements Option A: cap_steps + alpha scaling for predicted
and hypothesis path drawing to prevent brightness changes for long
prediction horizons. Use this file if you want to keep the original
`visualization_utils.py` intact and experiment with the Option A
strategy.
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple
import math

def draw_path_history(image: np.ndarray, track: Dict, P: np.ndarray, R_rect: np.ndarray = None) -> np.ndarray:
    """Draw historical path for a tracked object with a purple line.
    
    Args:
        image: Input image to draw on
        track: Track dictionary containing position history
        P: (3,4) Camera projection matrix
        R_rect: Optional (3,3) rectification matrix
    
    Returns:
        Image with drawn path
    """
    if 'history' not in track:
        return image
        
    history = track['history']
    if len(history) < 2:
        return image
        
    # Project 3D positions to 2D image plane
    points_3d = np.array(history)
    
    # Apply rectification if available (operate on 3D points)
    points = points_3d
    if R_rect is not None:
        # R_rect is (3,3) and should be applied to (N,3) points
        points = np.dot(R_rect, points_3d.T).T

    # Add homogeneous coordinate and project to image plane
    points_hom = np.hstack([points, np.ones((len(points), 1))])
    points_proj = np.dot(P, points_hom.T).T
    
    # Convert to pixel coordinates
    points_2d = points_proj[:, :2] / points_proj[:, 2:3]
    points_2d = points_2d.astype(np.int32)
    
    # Draw path with thick purple line
    cv2.polylines(image, [points_2d], False, (128, 0, 128), 3)
    
    return image


def draw_predicted_path(image: np.ndarray, track: Dict, P: np.ndarray, R_rect: np.ndarray = None,
                        color: Tuple[int, int, int] = (0, 255, 255), thickness: int = 2,
                        base_alpha: float = 0.6, cap_steps: int = 20) -> np.ndarray:
    """Draw predicted future path as a dashed line.

    Expects track['predictions'] to be a list of 3D (x,y,z) tuples in camera coords.
    """
    if 'predictions' not in track or not track['predictions']:
        return image

    preds_3d = np.array(track['predictions'], dtype=np.float32)
    if preds_3d.shape[0] < 1:
        return image

    # Apply rectification if available
    points = preds_3d
    if R_rect is not None:
        points = np.dot(R_rect, preds_3d.T).T

    # Project to image plane
    points_hom = np.hstack([points, np.ones((points.shape[0], 1), dtype=np.float32)])
    pts_proj = np.dot(P, points_hom.T).T
    pts_2d = pts_proj[:, :2] / pts_proj[:, 2:3]
    pts_2d = pts_2d.astype(np.int32)

    # Cap the number of steps we actually draw to keep visuals consistent across horizons
    total_steps = max(1, pts_2d.shape[0])
    draw_steps = min(total_steps, cap_steps)

    overlay = image.copy()
    for i in range(draw_steps - 1):
        # draw every other segment for dashed appearance
        if i % 2 == 0:
            p1 = tuple(pts_2d[i])
            p2 = tuple(pts_2d[i+1])
            try:
                cv2.line(overlay, p1, p2, color, thickness, lineType=cv2.LINE_AA)
            except Exception:
                continue

    # Scale alpha so longer horizons are visually fainter
    if total_steps <= cap_steps:
        alpha_eff = float(np.clip(base_alpha, 0.0, 1.0))
    else:
        alpha_eff = float(np.clip(base_alpha * (float(cap_steps) / float(total_steps)), 0.0, 1.0))

    try:
        blended = cv2.addWeighted(image, 1.0, overlay, alpha_eff, 0)
        return blended
    except Exception:
        return image


def draw_hypotheses(image: np.ndarray, track: Dict, P: np.ndarray, R_rect: np.ndarray = None,
                    color: Tuple[int, int, int] = (128, 0, 128), thickness: int = 1, base_alpha: float = 0.15,
                    cap_steps: int = 20) -> np.ndarray:
    """Draw multiple hypothesis trajectories as faint dashed lines.

    Expects track['hypotheses'] to be a list of hypothesis trajectories, each a list
    of 3D (x,y,z) tuples in camera coords.
    """
    if 'hypotheses' not in track or not track['hypotheses']:
        return image

    hyps = track['hypotheses']
    if len(hyps) == 0:
        return image

    overlay = image.copy()
    total_segments = 0

    for hyp in hyps:
        try:
            pts_3d = np.array(hyp, dtype=np.float32)
            if pts_3d.shape[0] < 2:
                continue

            pts = pts_3d
            if R_rect is not None:
                pts = np.dot(R_rect, pts_3d.T).T

            pts_hom = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
            proj = np.dot(P, pts_hom.T).T
            pts2 = proj[:, :2] / proj[:, 2:3]
            pts2 = pts2.astype(np.int32)

            # Draw dashed faint line for this hypothesis on overlay
            segs = 0
            max_draw = min(len(pts2), cap_steps)
            for i in range(max_draw - 1):
                if i % 2 == 0:
                    p1 = tuple(pts2[i])
                    p2 = tuple(pts2[i+1])
                    try:
                        cv2.line(overlay, p1, p2, color, thickness, lineType=cv2.LINE_AA)
                        segs += 1
                    except Exception:
                        continue
            total_segments += segs
        except Exception:
            continue

    # Scale alpha by total drawn segments relative to cap to avoid brightening
    ts = max(1, int(total_segments))
    if ts <= cap_steps:
        alpha_eff = float(np.clip(base_alpha, 0.0, 1.0))
    else:
        alpha_eff = float(np.clip(base_alpha * (float(cap_steps) / float(ts)), 0.0, 1.0))

    try:
        blended = cv2.addWeighted(image, 1.0, overlay, alpha_eff, 0)
        return blended
    except Exception:
        return image


def visualize_tracks_with_paths(image: np.ndarray, tracks: List[Dict], 
                              P: np.ndarray, R_rect: np.ndarray = None) -> np.ndarray:
    """Draw all tracked objects and their historical paths.
    
    Args:
        image: Input image
        tracks: List of track dictionaries with position history
        P: Camera projection matrix
        R_rect: Optional rectification matrix
        
    Returns:
        Annotated image
    """
    vis_img = image.copy()
    
    # Draw historical paths first (so they appear behind current positions)
    for track in tracks:
        vis_img = draw_path_history(vis_img, track, P, R_rect)
    # Draw hypothesis ensembles (faint) and then the main predicted future paths on top of history
    for track in tracks:
        vis_img = draw_hypotheses(vis_img, track, P, R_rect)
    for track in tracks:
        vis_img = draw_predicted_path(vis_img, track, P, R_rect)
    
    return vis_img
