"""
Hand Tracker using MediaPipe Tasks API
Strict enterprise audit compliance.
"""

import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:

    def __init__(self, model_path="models/hand_landmarker.task"):
        base_options = python.BaseOptions(
            model_asset_path=model_path
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def detect(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(time.time() * 1000)
        if timestamp <= self._last_timestamp_ms:
            timestamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        return result.hand_landmarks

    @staticmethod
    def extract_index_tip(hand_landmarks, width, height):
        tip = hand_landmarks[8]
        x = int(round(tip.x * width))
        y = int(round(tip.y * height))
        return max(0, min(width - 1, x)), max(0, min(height - 1, y))

    @staticmethod
    def extract_pinch_distance(hand_landmarks, width, height):
        thumb = hand_landmarks[4]
        index = hand_landmarks[8]

        x1 = thumb.x * width
        y1 = thumb.y * height
        x2 = index.x * width
        y2 = index.y * height

        return math.hypot(x2 - x1, y2 - y1)

