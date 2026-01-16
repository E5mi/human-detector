# Human Detection Desktop App

A simple desktop application for detecting humans in images using **YOLOv8** and **PySide6 (Qt for Python)**.

The application runs detection locally, allows adjusting detection sensitivity, and displays bounding boxes around detected people.

---

## Features

- Human detection using YOLOv8 (COCO class: `person`)
- Adjustable detection sensitivity:
  - **Sensitive** – higher recall (lower confidence threshold)
  - **Normal** – balanced detection
  - **Precise** – fewer false positives
- Optional bounding box rendering
- Offline inference

---

## Requirements

- Python 3.10 or newer
- OpenCV
- NumPy
- Ultralytics YOLO
- PySide6

---

## Running the Application

```bash
python human_detector.py
```

### Usage

1. Click **Load Image**
2. Select an image file (`.png`, `.jpg`, `.jpeg`)
3. Choose detection sensitivity
4. Toggle **Show detections** to display or hide bounding boxes

Detected humans are highlighted with green rectangles.

---

## Detection Configuration

- Model: `yolov8n.pt`
- Input image size: `640 × 640`
- Target class: `person`

Confidence thresholds:

| Mode       | Threshold |
|------------|-----------|
| Sensitive  | 0.30      |
| Normal     | 0.50      |
| Precise    | 0.70      |

Changing sensitivity only affects confidence filtering. The model itself is not retrained.

---

## Project Structure

```
.
├── human_detector.py        # Application entry point
├── README.md
```

---

## Notes

- Detection runs on the local machine.
- Performance depends on hardware and image resolution.
- Large images may take longer to process.

---

## Possible Improvements

- Run inference in a background thread
- Video and webcam support
- Batch image processing
- Export detection results

---

## License

This project is licensed under the Apache License 2.0.
See the LICENSE file for details.
