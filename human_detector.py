"""Simple desktop application for human detection using YOLO and PyQt."""

import sys

import cv2
import numpy as np
from ultralytics import YOLO

from PySide6.QtGui import QPixmap, QImage
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QFileDialog,
    QComboBox,
    QHBoxLayout,
    QCheckBox
)


YOLO_IMAGE_SIZE = 640
DEFAULT_CONFIDENCE = 0.5
CONF_THRESHOLDS = {
    "Sensitive": 0.3,
    "Normal": DEFAULT_CONFIDENCE,
    "Precise": 0.7,
}


class HumanDetectorApp(QWidget):
    def __init__(self):
        super().__init__()

        self._setup_window()
        self._setup_model()
        self._setup_state()
        self._setup_ui()
        self._setup_layout()
        self._setup_connections()

    # --- Setup ---

    def _setup_window(self):
        self.setWindowTitle("Human Detector")
        self.resize(900, 700)
    
    # TODO: lazy-loading the YOLO model or moving it to a background thread
    
    def _setup_model(self):
        self.model = YOLO("yolov8n.pt")

    def _setup_state(self):
        self.original_image: np.ndarray | None = None
        self.detected_image: np.ndarray | None = None
        self.detections: list[tuple[int, int, int, int, float]] = []

    def _setup_ui(self):
        # Theme
        self.setStyleSheet("""
            QWidget {
                background-color: #1e1e1e;
                color: #e0e0e0;
                font-size: 14px;
            }

            QPushButton {
                background-color: #3a3a3a;
                padding: 8px;
                border-radius: 6px;
            }

            QPushButton:hover {
                background-color: #505050;
            }
        """)

        # Image display
        self.image_label = QLabel("Load an image to detect humans")
        self.image_label.setAlignment(Qt.AlignCenter)

        # Status label
        self.status_label = QLabel("No image loaded")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #aaaaaa; font-size: 12px;")

        # Button
        self.load_btn = QPushButton("Load Image")


        # Precision selector
        self.precision_label = QLabel("Detection sensitivity")
        self.precision_label.setAlignment(Qt.AlignVCenter)

        self.precision_box = QComboBox()
        self.precision_box.addItems(["Sensitive", "Normal", "Precise"])
        self.precision_box.setCurrentText("Normal")
        self.precision_box.setToolTip(
            "Sensitive: detect more objects\n"
            "Normal: balanced accuracy\n"
            "Precise: fewer false positives"
        )

        self.show_boxes_checkbox = QCheckBox("Show detections")
        self.show_boxes_checkbox.setChecked(True)
        self.show_boxes_checkbox.stateChanged.connect(self.render_detections)

    def _setup_layout(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

        layout.addWidget(self.image_label, stretch=1)
        
        layout.addWidget(self.status_label)

        controls_layout = QHBoxLayout()
        controls_layout.addWidget(self.precision_label)
        controls_layout.addWidget(self.precision_box)
        controls_layout.addStretch()
        controls_layout.addWidget(self.show_boxes_checkbox)

        layout.addLayout(controls_layout)


        layout.addWidget(self.load_btn)

    def _setup_connections(self):
        self.load_btn.clicked.connect(self.load_image)
        self.precision_box.currentIndexChanged.connect(self.run_detection)

    # --- Detection pipeline ---

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg)"
        )

        if not file_path:
            return

        image = cv2.imread(file_path)

        if image is None:
            return

        self.original_image = image
        self.run_detection()

    def run_detection(self):
        if self.original_image is None:
            return
        
        image = self.original_image.copy()
        conf_threshold = self.get_confidence_threshold()

        results = self.model(image, imgsz=YOLO_IMAGE_SIZE)
        
        self.detections = []
        count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if cls == 0 and conf > conf_threshold:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    self.detections.append((x1, y1, x2, y2, conf))
                    count += 1

        self.render_detections()
        mode = self.precision_box.currentText()
        self.status_label.setText(
            f"Detected: {count} person(s) — {mode} mode, (confidence ≥ {conf_threshold:.2f})")

    def render_detections(self):
        if self.original_image is None:
            return

        image = self.original_image.copy()

        if self.show_boxes_checkbox.isChecked():
            for x1, y1, x2, y2, _ in self.detections:
                cv2.rectangle(image, (x1, y1), (x2, y2), (0,255,0), 2)
        
        self.detected_image = image
        self.show_image(image)

    def show_image(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = image_rgb.shape
        bytes_per_line = ch * w

        qimg = QImage(
            image_rgb.data,
            w,
            h,
            bytes_per_line,
            QImage.Format_RGB888
        )

        pixmap = QPixmap.fromImage(qimg)

        self.image_label.setPixmap(
            pixmap.scaled(
                self.image_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )
    
    def get_confidence_threshold(self):
        """Return confidence threshold based on selected sensitivity."""
        selected_mode = self.precision_box.currentText()
        return CONF_THRESHOLDS.get(selected_mode, DEFAULT_CONFIDENCE)



if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = HumanDetectorApp()
    window.show()
    sys.exit(app.exec())