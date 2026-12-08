
import cv2
import mediapipe as mp


class HandTracker:
    def __init__(
        self,
        max_hands=1,
        detection_confidence=0.7,
        tracking_confidence=0.7
    ):
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )

        self.results = None

    def find_hands(self, frame, draw=True):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb_frame)

        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS
                )

        return frame

    def get_landmarks(self, frame, hand_index=0):
        if not self.results or not self.results.multi_hand_landmarks:
            return []

        if hand_index >= len(self.results.multi_hand_landmarks):
            return []

        hand = self.results.multi_hand_landmarks[hand_index]

        height, width, _ = frame.shape
        landmarks = []

        for index, point in enumerate(hand.landmark):
            x = int(point.x * width)
            y = int(point.y * height)
            landmarks.append((index, x, y))

        return landmarks

    def close(self):
        self.hands.close()
