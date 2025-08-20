import cv2
import numpy as np

# Start webcam
cap = cv2.VideoCapture(0)

# Define HSV color range for a blue object (adjust as needed)
lower_blue = np.array([100, 150, 0])
upper_blue = np.array([140, 255, 255])

# Blank canvas to draw on
canvas = None
x1, y1 = 0, 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # Mirror image
    if canvas is None:
        canvas = np.zeros_like(frame)

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Create mask for blue
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Find contours of the blue object
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours and cv2.contourArea(max(contours, key=cv2.contourArea)) > 500:
        c = max(contours, key=cv2.contourArea)
        (x2, y2), radius = cv2.minEnclosingCircle(c)
        x2, y2 = int(x2), int(y2)

        if x1 == 0 and y1 == 0:
            x1, y1 = x2, y2
        else:
            # Draw line on canvas
            cv2.line(canvas, (x1, y1), (x2, y2), (255, 0, 0), 5)
        x1, y1 = x2, y2
    else:
        x1, y1 = 0, 0

    # Merge canvas with webcam feed
    combined = cv2.add(frame, canvas)

    cv2.imshow("Virtual Painter", combined)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
