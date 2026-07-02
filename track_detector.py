"""
=============================================================================
track_detector.py — Roboflow API Track Detection & ROI Generation
=============================================================================

Uses the Roboflow Inference SDK (general-segmentation-api) to detect 
the railway tracks, replacing the old OpenCV-based approach.
"""

import cv2
import numpy as np
import config as cfg
from inference_sdk import InferenceHTTPClient

class TrackDetector:
    """Detects railway tracks using Roboflow Inference API."""

    def __init__(self, frame_width, frame_height):
        self.W = frame_width
        self.H = frame_height

        self._smoothed_polygon = None
        self._frame_count = 0
        self._default_polygon = self._build_default_polygon()
        self._last_valid_polygon = self._default_polygon.copy()

        print("============================================================")
        print("Connecting to Roboflow API for Track Segmentation...")
        import os
        self.client = InferenceHTTPClient(
            api_url="https://serverless.roboflow.com",
            api_key=os.environ.get("ROBOFLOW_API_KEY", "YOUR_API_KEY_HERE")
        )
        print("✅ Roboflow API initialized.")
        print("============================================================")

    def detect(self, frame):
        """
        Process one frame using Roboflow API. Returns:
          - roi_polygon: smoothed track ROI
          - left_line: None (deprecated)
          - right_line: None (deprecated)
          - vp: None (deprecated)
          - edges: empty (deprecated)
        """
        self._frame_count += 1
        raw_polygon = None

        # Only call the API every N frames to maintain performance
        if self._frame_count % cfg.TRACK_DETECTION_INTERVAL == 1 or self._frame_count == 1:
            try:
                # API Call
                result = self.client.run_workflow(
                    workspace_name="adi-giedi",
                    workflow_id="general-segmentation-api",
                    images={"image": frame},
                    parameters={"classes": "0, rail, track"},
                    use_cache=True
                )
                
                if isinstance(result, list):
                    result = result[0]
                    
                raw_polygon = self._parse_polygon(result)
            except Exception as e:
                print(f"[Warning] Roboflow API Error: {e}")

        # Temporal smoothing
        if raw_polygon is not None:
            roi_polygon = self._smooth_polygon(raw_polygon)
            self._last_valid_polygon = roi_polygon
        else:
            roi_polygon = self._last_valid_polygon

        return roi_polygon, None, None, None, np.zeros_like(frame[:,:,0])

    def _parse_polygon(self, result):
        """Parse the Roboflow API JSON response to extract the track polygon."""
        if not isinstance(result, dict):
            return None
            
        preds = []
        # Normal structure might be result['predictions']['predictions'] or result['predictions']
        if 'predictions' in result:
            if isinstance(result['predictions'], dict) and 'predictions' in result['predictions']:
                preds = result['predictions']['predictions']
            elif isinstance(result['predictions'], list):
                preds = result['predictions']
                
        # Deep fallback search
        if not preds:
            for k, v in result.items():
                if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict) and 'points' in v[0]:
                    preds = v
                    break
                elif isinstance(v, dict) and 'predictions' in v and isinstance(v['predictions'], list):
                    preds = v['predictions']
                    break

        if preds and isinstance(preds, list):
            valid_preds = [p for p in preds if 'points' in p and len(p['points']) >= 3]
            if valid_preds:
                # Find the largest segmented object
                best_pred = max(valid_preds, key=lambda p: p.get('width', 0) * p.get('height', 0))
                points = best_pred['points']
                return np.array([[int(pt['x']), int(pt['y'])] for pt in points], dtype=np.int32)
                
        return None

    def _build_default_polygon(self):
        """Default fallback polygon."""
        return np.array([
            [int(self.W * 0.42), int(self.H * 0.35)], 
            [int(self.W * 0.58), int(self.H * 0.35)], 
            [int(self.W * 0.90), self.H - 1],         
            [int(self.W * 0.10), self.H - 1],         
        ], dtype=np.int32)

    def _smooth_polygon(self, raw_polygon):
        """EMA smoothing for polygon vertices."""
        if self._smoothed_polygon is None or self._frame_count <= cfg.SMOOTHING_WARMUP_FRAMES:
            self._smoothed_polygon = raw_polygon.astype(np.float64)
            return raw_polygon

        # If the number of points changed (segmentation returns varying number of points),
        # we can't do direct EMA on the vertices. We just return the raw polygon 
        # and update the smoothed state.
        if len(self._smoothed_polygon) != len(raw_polygon):
            self._smoothed_polygon = raw_polygon.astype(np.float64)
            return raw_polygon

        alpha = cfg.TEMPORAL_SMOOTHING_ALPHA
        raw = raw_polygon.astype(np.float64)
        prev = self._smoothed_polygon

        clamped = raw # Simplified for arbitrary polygons
        self._smoothed_polygon = alpha * clamped + (1 - alpha) * prev

        return self._smoothed_polygon.astype(np.int32)
