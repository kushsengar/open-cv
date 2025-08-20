import cv2
import mediapipe as mp

# Initialize mediapipe hand detection
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Open webcam
cap = cv2.VideoCapture(0)

# Canvas to draw on
canvas = None
draw_color = (255,255,255)  # Blue brush

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Mirror image
    h, w, c = frame.shape
    if canvas is None:
        canvas = frame.copy() * 0  # Empty black canvas

    # Convert frame to RGB for mediapipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Index fingertip landmark
            x = int(hand_landmarks.landmark[8].x * w)
            y = int(hand_landmarks.landmark[8].y * h)

            # Draw circle on fingertip
            cv2.circle(frame, (x, y), 10, draw_color, -1)

            # Draw on canvas
            cv2.circle(canvas, (x, y), 10, draw_color, -1)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Merge canvas with original frame
    combined = cv2.addWeighted(frame, 0.7, canvas, 0.5, 0)

    cv2.imshow("Finger Painter", combined)

    if cv2.waitKey(1) & 0xFF == 27:  # Esc to exit
        break

cap.release()
cv2.destroyAllWindows()
