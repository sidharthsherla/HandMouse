import cv2
import pyautogui
import numpy as np
import time
from HandTrackingModule import handDetector  # Import your hand tracking class

# Screen size
screen_w, screen_h = pyautogui.size()

# Initialize detector
detector = handDetector(detectionCon=0.7, maxHands=1)

# Smoothing parameters
prev_x, prev_y = 0, 0
smoothening = 0.2

# Click debounce timer
last_click_time = 0

def exponential_moving_average(prev, new, alpha):
    return prev + alpha * (new - prev)

def run_virtual_mouse():
    global prev_x, prev_y, last_click_time

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        frame = detector.findHands(frame)
        lmList, bbox = detector.findPosition(frame)

        if lmList:
            # Get index (8) and middle finger tip (12)
            x1, y1 = lmList[8][1], lmList[8][2]
            x2, y2 = lmList[12][1], lmList[12][2]

            # Calculate distance between tips
            dist = np.hypot(x2 - x1, y2 - y1)

            # Map index finger tip coordinates to screen coordinates
            screen_x = np.interp(x1, (100, frame.shape[1] - 100), (0, screen_w))
            screen_y = np.interp(y1, (100, frame.shape[0] - 100), (0, screen_h))

            # Smooth the cursor movement
            curr_x = exponential_moving_average(prev_x, screen_x, smoothening)
            curr_y = exponential_moving_average(prev_y, screen_y, smoothening)

            # If fingers close, move cursor
            if dist < 60:
                pyautogui.moveTo(curr_x, curr_y)
            # If fingers far apart, click once (with debounce)
            elif dist >= 60 and time.time() - last_click_time > 0.5:
                pyautogui.click()
                last_click_time = time.time()

            prev_x, prev_y = curr_x, curr_y

            # Draw for visualization
            cv2.circle(frame, (x1, y1), 10, (0, 255, 0), cv2.FILLED)
            cv2.circle(frame, (x2, y2), 10, (0, 0, 255), cv2.FILLED)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 3)
            cv2.putText(frame, f'Distance: {int(dist)}', (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Virtual Mouse", frame)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC key to exit
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_virtual_mouse()
