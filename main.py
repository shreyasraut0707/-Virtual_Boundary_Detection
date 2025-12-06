"""
Hand Tracking with Virtual Boundary Detection
==============================================
A simple computer vision project that tracks hand position
and warns when approaching a virtual danger zone.

Author: Shreyas
Date: December 2025
Course: Interview Assignment - Arvyax Internship

Techniques used:
- HSV color segmentation for skin detection
- Contour analysis for hand shape
- Convex hull for fingertip detection
- Euclidean distance for proximity calculation
"""

import cv2
import numpy as np
import time
import math

# ----- Configuration Parameters -----
# These values work well for Indian/brown skin tones
# You can adjust them if needed for different lighting

# HSV range for skin color (two ranges to cover different tones)
SKIN_LOWER = np.array([0, 20, 70], dtype=np.uint8)
SKIN_UPPER = np.array([20, 255, 255], dtype=np.uint8)
SKIN_LOWER2 = np.array([170, 20, 70], dtype=np.uint8) 
SKIN_UPPER2 = np.array([180, 255, 255], dtype=np.uint8)

# Distance thresholds (in pixels)
DANGER_DISTANCE = 50
WARNING_DISTANCE = 130

# Hand size limits (helps filter out noise)
MIN_HAND_SIZE = 4000
MAX_HAND_SIZE = 80000


def detect_skin(frame):
    """
    Convert frame to HSV and create a mask for skin-colored pixels.
    Uses two HSV ranges because skin color wraps around in hue values.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # create masks for both skin color ranges
    mask1 = cv2.inRange(hsv, SKIN_LOWER, SKIN_UPPER)
    mask2 = cv2.inRange(hsv, SKIN_LOWER2, SKIN_UPPER2)
    
    # combine the masks
    skin_mask = cv2.bitwise_or(mask1, mask2)
    
    # clean up noise using morphological operations
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    skin_mask = cv2.GaussianBlur(skin_mask, (5, 5), 0)
    
    return skin_mask


def find_hand_contour(mask, frame_width):
    """
    Find the hand contour from the skin mask.
    Looks for the largest contour that matches hand-like properties.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None
    
    best_contour = None
    best_score = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # filter by size
        if area < MIN_HAND_SIZE or area > MAX_HAND_SIZE:
            continue
        
        # check aspect ratio (hand shouldnt be too thin or too wide)
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = w / h if h > 0 else 0
        
        if aspect_ratio < 0.25 or aspect_ratio > 4.0:
            continue
        
        # prefer contours on the right side of frame (where danger zone is)
        center_x = x + w // 2
        position_bonus = center_x / frame_width
        
        # calculate score based on area and position
        score = area * (0.5 + position_bonus)
        
        if score > best_score:
            best_score = score
            best_contour = cnt
    
    return best_contour


def find_fingertips(contour):
    """
    Use convex hull and convexity defects to find fingertip points.
    This works by finding the valleys between fingers.
    """
    if contour is None or len(contour) < 5:
        return []
    
    # get convex hull indices (not points)
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    
    if len(hull_indices) < 4:
        return []
    
    # find convexity defects
    try:
        defects = cv2.convexityDefects(contour, hull_indices)
    except:
        return []
    
    if defects is None:
        return []
    
    fingertips = []
    
    for i in range(defects.shape[0]):
        start_idx, end_idx, far_idx, depth = defects[i, 0]
        
        start_pt = tuple(contour[start_idx][0])
        end_pt = tuple(contour[end_idx][0])
        far_pt = tuple(contour[far_idx][0])
        
        # calculate angle at the defect point using cosine rule
        side_a = math.sqrt((end_pt[0] - start_pt[0])**2 + (end_pt[1] - start_pt[1])**2)
        side_b = math.sqrt((far_pt[0] - start_pt[0])**2 + (far_pt[1] - start_pt[1])**2)
        side_c = math.sqrt((end_pt[0] - far_pt[0])**2 + (end_pt[1] - far_pt[1])**2)
        
        # avoid division by zero
        if side_b * side_c == 0:
            continue
        
        angle = math.acos((side_b**2 + side_c**2 - side_a**2) / (2 * side_b * side_c))
        
        # angle less than 90 degrees indicates a finger gap
        if angle < math.pi / 2:
            fingertips.append(start_pt)
            fingertips.append(end_pt)
    
    # remove duplicate points that are close together
    unique_tips = []
    for tip in fingertips:
        is_duplicate = False
        for existing in unique_tips:
            dist = math.sqrt((tip[0] - existing[0])**2 + (tip[1] - existing[1])**2)
            if dist < 25:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_tips.append(tip)
    
    # also add topmost point as a fingertip candidate
    if len(contour) > 0:
        topmost = tuple(contour[contour[:, :, 1].argmin()][0])
        unique_tips.append(topmost)
    
    return unique_tips[:6]  # return max 6 points


def get_contour_center(contour):
    """Calculate the center point of a contour using moments."""
    if contour is None:
        return None
    
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        return None
    
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return (cx, cy)


class VirtualBoundary:
    """
    Represents the virtual danger zone on screen.
    Draws as a rectangle and calculates distances to it.
    """
    
    def __init__(self, frame_width, frame_height):
        # place the box on the right side of screen
        margin = 50
        box_w = 200
        box_h = 300
        
        self.x1 = frame_width - margin - box_w
        self.y1 = (frame_height - box_h) // 2
        self.x2 = frame_width - margin
        self.y2 = self.y1 + box_h
    
    def calc_distance(self, point):
        """Calculate distance from a point to the boundary box."""
        if point is None:
            return float('inf')
        
        px, py = point
        
        # if point is inside box, distance is 0
        if self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2:
            return 0
        
        # find closest point on rectangle edge
        closest_x = max(self.x1, min(px, self.x2))
        closest_y = max(self.y1, min(py, self.y2))
        
        # euclidean distance
        return math.sqrt((px - closest_x)**2 + (py - closest_y)**2)
    
    def get_min_distance(self, points):
        """Get minimum distance from a list of points."""
        if not points:
            return float('inf')
        
        distances = [self.calc_distance(p) for p in points]
        return min(distances)
    
    def draw(self, frame, state):
        """Draw the boundary box with color based on state."""
        if state == "DANGER":
            color = (0, 0, 255)  # red
            thickness = 5
        elif state == "WARNING":
            color = (0, 165, 255)  # orange
            thickness = 4
        else:
            color = (0, 255, 0)  # green
            thickness = 3
        
        cv2.rectangle(frame, (self.x1, self.y1), (self.x2, self.y2), color, thickness)
        cv2.putText(frame, "DANGER ZONE", (self.x1, self.y1 - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def classify_state(distance):
    """Determine the safety state based on distance."""
    if distance <= DANGER_DISTANCE:
        return "DANGER"
    elif distance <= WARNING_DISTANCE:
        return "WARNING"
    else:
        return "SAFE"


def draw_info_overlay(frame, state, distance, fps, hand_found):
    """Draw the status information on the frame."""
    height, width = frame.shape[:2]
    
    # draw semi-transparent background box
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (300, 140), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # choose color based on state
    if state == "DANGER":
        color = (0, 0, 255)
        state_text = "!!! DANGER !!!"
    elif state == "WARNING":
        color = (0, 165, 255)
        state_text = "WARNING"
    else:
        color = (0, 255, 0)
        state_text = "SAFE"
    
    # draw state
    cv2.putText(frame, f"State: {state_text}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    # draw distance
    if distance == float('inf'):
        dist_str = "Distance: --"
    else:
        dist_str = f"Distance: {int(distance)} px"
    cv2.putText(frame, dist_str, (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # draw fps
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # draw hand detection status
    hand_text = "Hand: Detected" if hand_found else "Hand: Not found"
    hand_color = (0, 255, 0) if hand_found else (128, 128, 128)
    cv2.putText(frame, hand_text, (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, hand_color, 1)
    
    # draw big flashing warning for danger state
    if state == "DANGER":
        # make it flash by checking time
        if int(time.time() * 4) % 2 == 0:
            warning_text = "DANGER DANGER"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 2.0
            thickness = 4
            
            # center the text
            text_size = cv2.getTextSize(warning_text, font, scale, thickness)[0]
            text_x = (width - text_size[0]) // 2
            text_y = height - 60
            
            # draw with black outline for visibility
            cv2.putText(frame, warning_text, (text_x, text_y), font, scale, (0, 0, 0), thickness + 4)
            cv2.putText(frame, warning_text, (text_x, text_y), font, scale, (0, 0, 255), thickness)


def draw_hand_markers(frame, contour, fingertips, center):
    """Draw the hand contour and detected points."""
    if contour is not None:
        # draw hand outline
        cv2.drawContours(frame, [contour], -1, (255, 0, 255), 2)
        
        # draw convex hull
        hull = cv2.convexHull(contour)
        cv2.drawContours(frame, [hull], -1, (255, 255, 0), 1)
    
    # draw fingertip points
    for pt in fingertips:
        cv2.circle(frame, pt, 10, (0, 255, 0), -1)
        cv2.circle(frame, pt, 12, (255, 255, 255), 2)
    
    # draw center point
    if center is not None:
        cv2.circle(frame, center, 6, (255, 0, 0), -1)


def main():
    """Main function - runs the hand tracking loop."""
    print("=" * 50)
    print("  Hand Tracking - Virtual Boundary Detection")
    print("  Arvyax Internship Assignment")
    print("  Author: Shreyas | December 2025")
    print("=" * 50)
    print("\nControls:")
    print("  q - Quit the program")
    print("  m - Toggle mask view (for debugging)")
    print("-" * 50)
    
    # open webcam
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Error: Could not open camera!")
        return
    
    # read one frame to get dimensions
    ret, frame = camera.read()
    if not ret:
        print("Error: Could not read from camera!")
        return
    
    frame_h, frame_w = frame.shape[:2]
    print(f"Camera resolution: {frame_w}x{frame_h}")
    print("\nStarting... Show your hand to the camera!")
    
    # create the virtual boundary
    boundary = VirtualBoundary(frame_w, frame_h)
    
    # fps tracking variables
    fps = 0
    frame_count = 0
    start_time = time.time()
    
    show_mask = False
    
    # main loop
    while True:
        ret, frame = camera.read()
        if not ret:
            print("Lost camera feed!")
            break
        
        # flip frame horizontally (mirror effect)
        frame = cv2.flip(frame, 1)
        
        # detect skin regions
        mask = detect_skin(frame)
        
        # find hand contour
        hand_contour = find_hand_contour(mask, frame_w)
        
        # find fingertips
        fingertips = find_fingertips(hand_contour)
        
        # get hand center
        hand_center = get_contour_center(hand_contour)
        
        # collect all points for distance checking
        check_points = list(fingertips)
        if hand_center:
            check_points.append(hand_center)
        
        # calculate distance and state
        min_distance = boundary.get_min_distance(check_points)
        current_state = classify_state(min_distance)
        
        # draw everything on frame
        boundary.draw(frame, current_state)
        draw_hand_markers(frame, hand_contour, fingertips, hand_center)
        draw_info_overlay(frame, current_state, min_distance, fps, hand_contour is not None)
        
        # update fps counter
        frame_count += 1
        elapsed = time.time() - start_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            start_time = time.time()
        
        # display the frame
        if show_mask:
            mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            combined = np.hstack([frame, mask_colored])
            cv2.imshow("Hand Tracker", combined)
        else:
            cv2.imshow("Hand Tracker", frame)
        
        # check for key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\nQuitting...")
            break
        elif key == ord('m'):
            show_mask = not show_mask
            print(f"Mask view: {'ON' if show_mask else 'OFF'}")
    
    # cleanup
    camera.release()
    cv2.destroyAllWindows()
    print("Done!")


# run the program
if __name__ == "__main__":
    main()
