
class GestureDetector:

    def detect(self, landmarks, frame_width, frame_height):
        if not landmarks:
            return "NO HAND", None

        # MediaPipe landmark coordinates
        index_tip = landmarks[8]
        index_pip = landmarks[6]

        middle_tip = landmarks[12]
        middle_pip = landmarks[10]

        ring_tip = landmarks[16]
        ring_pip = landmarks[14]

        pinky_tip = landmarks[20]
        pinky_pip = landmarks[18]

        # Check whether each finger is raised
        index_up = index_tip[2] < index_pip[2]
        middle_up = middle_tip[2] < middle_pip[2]
        ring_up = ring_tip[2] < ring_pip[2]
        pinky_up = pinky_tip[2] < pinky_pip[2]

        cursor = (index_tip[1], index_tip[2])

        # Two fingers: pause/select
        if index_up and middle_up:
            return "READY", cursor

        # Index finger only: draw
        if index_up and not middle_up:
            return "DRAWING", cursor

        # Fist or other gesture: stop
        return "STOP", cursor
