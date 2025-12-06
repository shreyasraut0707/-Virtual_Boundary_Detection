# Hand Tracking - Virtual Boundary Detection

A computer vision project that tracks hand position in real-time and triggers warnings when the hand approaches a virtual danger zone.

**Author:** Shreyas  
**Date:** December 2025  
**Purpose:** Arvyax Internship Assignment

---

## Project Overview

This project demonstrates real-time hand tracking using classical computer vision techniques. When the user's hand approaches a virtual boundary on the screen, the system displays visual warnings.

### Features

- Real-time hand detection using skin color segmentation
- Fingertip detection using convex hull analysis
- Virtual danger zone with distance-based alerts
- Three states: SAFE, WARNING, DANGER
- Flashing "DANGER DANGER" warning when boundary is touched
- Runs at 25-30 FPS on CPU

---

## How It Works

### 1. Skin Detection

The program converts each video frame to HSV color space and creates a mask for skin-colored pixels. Two HSV ranges are used to handle different skin tones.

### 2. Hand Contour Detection

From the skin mask, we find contours and select the one that best matches hand characteristics (size, aspect ratio, position).

### 3. Fingertip Detection

Using convex hull and convexity defects, we identify the valleys between fingers. The points on either side of these valleys are potential fingertips.

### 4. Distance Calculation

We calculate the Euclidean distance from detected points (fingertips and hand center) to the virtual boundary box.

### 5. State Classification

Based on distance:

- **SAFE** (green): Hand is far from boundary (>130 pixels)
- **WARNING** (orange): Hand is approaching (50-130 pixels)
- **DANGER** (red): Hand is touching or very close (<50 pixels)

---

## Requirements

- Python 3.7 or higher
- OpenCV
- NumPy
- Webcam

---

## Installation

1. Make sure Python is installed on your system

2. Install required packages:

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install opencv-python numpy
```

---

## Usage

Run the program:

```bash
python main.py
```

### Controls

| Key | Action                        |
| --- | ----------------------------- |
| q   | Quit the program              |
| m   | Toggle mask view (debug mode) |

### Tips for Best Results

- Use in a well-lit room
- Avoid wearing skin-colored clothing
- Keep background simple if possible
- Position your hand clearly in front of camera

---

## Project Structure

```
Project/
├── main.py              # Main program file
├── requirements.txt     # Python dependencies
└── README.md            # This documentation
```

---

## Technical Details

### Libraries Used

- **OpenCV** - Image processing and computer vision operations
- **NumPy** - Numerical operations on image arrays

### Techniques Applied

- HSV color space conversion for skin detection
- Morphological operations (opening, closing) to clean noise
- Contour detection and analysis
- Convex hull computation
- Convexity defects for fingertip detection
- Euclidean distance measurement

### Performance

- Target: >= 8 FPS
- Achieved: ~25-30 FPS on typical laptop CPU

---

## Limitations

- Works best with consistent lighting
- May need HSV value adjustment for very light or very dark skin tones
- Background with skin-like colors can cause false detections
- Single hand tracking only

---

## Future Improvements

- Add dynamic skin color calibration tool
- Implement gesture recognition
- Support multiple hand tracking
- Allow user to reposition the danger zone

---

**Submission Date:** December 2025
