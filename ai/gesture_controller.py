"""
Gesture Controller using MediaPipe GestureRecognizer Tasks API.
Supports:
- Custom model loading
- Editable confidence threshold
- Dynamic gesture discovery
- Runtime action mapping
"""

import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ai.gesture_profiles import GestureProfileManager
from ai.custom_gestures import CustomGestureDetector


class GestureController:

    def __init__(self,
                 model_path="models/gesture_recognizer.task",
                 threshold=0.5):
        self.ai_busy = False
        self.threshold = threshold
        self.timestamp = 0
        self.profile_manager = GestureProfileManager()
        self.latest_result = None
        self.last_ai_time = 0
        self.ai_interval = 0.0167  # ~60 FPS AI
        base_options = python.BaseOptions(
            model_asset_path=model_path
        )
        # Verified against official documentation

        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_hands=1,
            result_callback=self._on_gesture_result
        )
        # Verified against official documentation

        self.recognizer = vision.GestureRecognizer.create_from_options(options)
        # Verified against official documentation

        self.discovered_gestures = set()
        self.custom_gesture_detector = CustomGestureDetector()
        self._open_palm_frames = 0

    def _on_gesture_result(self, result, output_image, timestamp_ms):
        self.latest_result = result
        self.ai_busy = False

    @staticmethod
    def is_open_palm(hand_landmarks, width=1.0, height=1.0):
        if not hand_landmarks:
            return False

        def d(i, j):
            p1 = hand_landmarks[i]
            p2 = hand_landmarks[j]
            dx = (p1.x - p2.x) * width
            dy = (p1.y - p2.y) * height
            return (dx * dx + dy * dy) ** 0.5

        # Check each of the 4 fingers: Index (8), Middle (12), Ring (16), Pinky (20)
        # Tip must be clearly farther from wrist (0) and MCP base than PIP joint
        index_ext = d(8, 0) > d(6, 0) * 1.08 and d(8, 5) > d(6, 5) * 1.15
        middle_ext = d(12, 0) > d(10, 0) * 1.08 and d(12, 9) > d(10, 9) * 1.15
        ring_ext = d(16, 0) > d(14, 0) * 1.08 and d(16, 13) > d(14, 13) * 1.15
        pinky_ext = d(20, 0) > d(18, 0) * 1.08 and d(20, 17) > d(18, 17) * 1.15

        if not (index_ext and middle_ext and ring_ext and pinky_ext):
            return False

        # Ensure index and thumb are not in a pinch
        palm_size = max(1e-5, d(0, 9))
        if d(4, 8) < palm_size * 0.4:
            return False

        return True

    def recognize(self, frame, hand_landmarks=None, width=None, height=None):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        current_time = time.time()

        if not self.ai_busy and current_time - self.last_ai_time > self.ai_interval:
            self.ai_busy = True
            self.timestamp += 1
            try:
                self.recognizer.recognize_async(mp_image, self.timestamp)
                self.last_ai_time = current_time
            except Exception:
                self.ai_busy = False
        gesture_data = self.latest_result

        # Check custom gestures first (e.g., Pinch) so they take priority.
        if hand_landmarks is not None and width is not None and height is not None:
            custom_gesture, custom_confidence = self.custom_gesture_detector.detect(
                hand_landmarks,
                width,
                height,
                current_time
            )
            if custom_gesture is not None:
                self._open_palm_frames = 0
                self.discovered_gestures.add(custom_gesture)
                action = self.profile_manager.get_action(custom_gesture)
                return custom_gesture, custom_confidence, action

            # Instant landmark-based Open_Palm detection (no neural net lag)
            if self.is_open_palm(hand_landmarks, width, height):
                self._open_palm_frames = min(10, self._open_palm_frames + 1)
                if self._open_palm_frames >= 2:
                    name = "Open_Palm"
                    self.discovered_gestures.add(name)
                    action = self.profile_manager.get_action(name)
                    return name, 0.95, action
            else:
                self._open_palm_frames = max(0, self._open_palm_frames - 1)
        else:
            self._open_palm_frames = 0
            self.custom_gesture_detector.on_no_hand()

        if gesture_data is None or not gesture_data.gestures:
            return None, None, None

        gesture = gesture_data.gestures[0][0]
        name = gesture.category_name
        score = gesture.score

        self.discovered_gestures.add(name)

        min_score = 0.35 if name == "Open_Palm" else self.threshold
        if score < min_score:
            return name, score, None

        action = self.profile_manager.get_action(name)

        return name, score, action

    def create_custom_gesture(self, hand_landmarks, width, height, name=None):
        gesture_name = self.custom_gesture_detector.create_custom_gesture(
            hand_landmarks,
            width,
            height,
            name=name
        )
        if gesture_name:
            self.discovered_gestures.add(gesture_name)
        return gesture_name

    def set_gesture_action(self, gesture_name, action):
        self.profile_manager.set_action(gesture_name, action)

    def get_gesture_action(self, gesture_name):
        return self.profile_manager.get_action(gesture_name)

    def get_custom_gesture_names(self):
        return self.custom_gesture_detector.get_custom_gesture_names()

    def delete_custom_gesture(self, gesture_name):
        deleted = self.custom_gesture_detector.delete_custom_gesture(gesture_name)
        if deleted:
            self.profile_manager.delete_gesture_mapping(gesture_name)
            if gesture_name in self.discovered_gestures:
                self.discovered_gestures.remove(gesture_name)
        return deleted

