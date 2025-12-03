import cv2
import numpy as np
import math

def nothing(x):
    """Callback function for trackbars (does nothing)."""
    pass

def calculate_distance_to_rect(point, rect):
    px, py = point
    rx, ry, rw, rh = rect
    
    dx = max(rx - px, 0, px - (rx + rw))

    dy = max(ry - py, 0, py - (ry + rh))
    return math.sqrt(dx*dx + dy*dy)

def main():
    cap = cv2.VideoCapture(0)
    cap.set(3, 640)
    cap.set(4, 480)
    cv2.namedWindow("Settings")
    cv2.resizeWindow("Settings", 300, 300)

    cv2.createTrackbar("Lower-Hue", "Settings", 0, 179, nothing)
    cv2.createTrackbar("Lower-Sat", "Settings", 20, 255, nothing)
    cv2.createTrackbar("Lower-Val", "Settings", 70, 255, nothing)
    cv2.createTrackbar("Upper-Hue", "Settings", 20, 179, nothing)
    cv2.createTrackbar("Upper-Sat", "Settings", 255, 255, nothing)
    cv2.createTrackbar("Upper-Val", "Settings", 255, 255, nothing)

    virtual_obj_rect = (400, 50, 150, 150) 
    
    WARNING_DIST = 120 

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        l_h = cv2.getTrackbarPos("Lower-Hue", "Settings")
        l_s = cv2.getTrackbarPos("Lower-Sat", "Settings")
        l_v = cv2.getTrackbarPos("Lower-Val", "Settings")
        u_h = cv2.getTrackbarPos("Upper-Hue", "Settings")
        u_s = cv2.getTrackbarPos("Upper-Sat", "Settings")
        u_v = cv2.getTrackbarPos("Upper-Val", "Settings")

        lower_bound = np.array([l_h, l_s, l_v])
        upper_bound = np.array([u_h, u_s, u_v])

        mask = cv2.inRange(hsv, lower_bound, upper_bound)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        state = "SAFE"
        distance = 9999
        fingertip = None

        if len(contours) > 0:
            max_contour = max(contours, key=cv2.contourArea)
            
            if cv2.contourArea(max_contour) > 1000:
                hull = cv2.convexHull(max_contour)
                
                cv2.drawContours(frame, [hull], -1, (0, 255, 255), 2)
                
                topmost = tuple(hull[hull[:, :, 1].argmin()][0])
                fingertip = topmost
                
                distance = calculate_distance_to_rect(fingertip, virtual_obj_rect)
                
                if distance == 0:
                    state = "DANGER"
                elif distance < WARNING_DIST:
                    state = "WARNING"
                else:
                    state = "SAFE"
                    
                obj_center_x = virtual_obj_rect[0] + virtual_obj_rect[2] // 2
                obj_center_y = virtual_obj_rect[1] + virtual_obj_rect[3] // 2
                
                line_color = (0, 255, 0) # Green
                if state == "WARNING": line_color = (0, 255, 255) # Yellow
                if state == "DANGER": line_color = (0, 0, 255) # Red
                
                cv2.line(frame, fingertip, (obj_center_x, obj_center_y), line_color, 2)
                cv2.circle(frame, fingertip, 8, (255, 0, 255), -1)
        
        rx, ry, rw, rh = virtual_obj_rect
        rect_color = (0, 255, 0)
        if state == "WARNING": rect_color = (0, 255, 255)
        if state == "DANGER": rect_color = (0, 0, 255)
        
        cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), rect_color, 3)
        
        cv2.putText(frame, f"STATE: {state}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, rect_color, 2)
        cv2.putText(frame, f"DIST: {int(distance)}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        if state == "DANGER":
            cv2.putText(frame, "DANGER DANGER", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

        cv2.imshow("Original", frame)
        cv2.imshow("Mask", mask)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()