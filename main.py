import sys
import os
import cv2
import numpy as np
import traceback
import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QLabel, QPushButton, QFileDialog, QRadioButton, QGroupBox,
                            QProgressBar, QMessageBox, QListWidget, QSplitter, QSizePolicy)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap, QIcon
from threading import Thread

# Import utils with error handling
try:
    from utils.detection import Detector
    from utils.reid import ReidExtractor
    from utils.tracker import Tracker
    from utils.video_processor import VideoProcessor
except ImportError as e:
    print(f"Error importing modules: {e}")
    # Create dummy classes to prevent crashes
    class Dummy:
        def __init__(self, *args, **kwargs): pass
        def __call__(self, *args, **kwargs): return Dummy()
        def __getattr__(self, name): return Dummy()
    Detector = ReidExtractor = Tracker = VideoProcessor = Dummy

class PersonSearchApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Person Search System")
        self.setGeometry(100, 100, 1200, 800)
        self.setup_ui()  # This calls the setup_ui method
        
        # Initialize models
        self.detector = None
        self.reid_extractor = None
        self.tracker = None
        self.video_processor = None
        self.query_features = None
        self.query_image_path = None
        self.video_path = None
        
        # Create data directories
        os.makedirs("data/uploads", exist_ok=True)
        os.makedirs("data/registered", exist_ok=True)
        os.makedirs("models", exist_ok=True)
        
        # Try to initialize models
        self.initialize_models()
        
    def initialize_models(self):
        try:
            # Use GPU if available
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
            yolo_path = "models/yolov5s.pt"
            reid_path = "models/osnet_ain_x1_0_imagenet.pth"
            
            # Download YOLOv5 if missing
            if not os.path.exists(yolo_path):
                self.download_model(
                    "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt",
                    yolo_path
                )
            
            # Create OSNet if missing
            if not os.path.exists(reid_path):
                self.save_osnet_model(reid_path)
            
            if os.path.exists(yolo_path) and os.path.exists(reid_path):
                self.detector = Detector(yolo_path, device=device)
                self.reid_extractor = ReidExtractor(reid_path, device=device)
                self.tracker = Tracker(self.reid_extractor)
                self.statusBar().showMessage(f"Models loaded successfully on {device.upper()}", 5000)
            else:
                QMessageBox.warning(self, "Model Error", 
                                   "Some models are missing. Person detection will not work.")
        except Exception as e:
            QMessageBox.critical(self, "Initialization Error", 
                                f"Failed to initialize models: {str(e)}\n\n{traceback.format_exc()}")
    
    def save_osnet_model(self, save_path):
        try:
            import torchreid
            model = torchreid.models.build_model(
                "osnet_ain_x1_0",
                num_classes=1,
                pretrained=True
            )
            torchreid.utils.save_pretrained_weights(model, save_path)
            return True
        except Exception as e:
            QMessageBox.critical(self, "Model Save Error", 
                                f"Failed to save OSNet model: {str(e)}")
            return False
    
    def download_model(self, url, save_path):
        try:
            import requests
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                with open(save_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
            return True
        except Exception as e:
            QMessageBox.critical(self, "Download Error", 
                                f"Failed to download model: {str(e)}")
            return False

    def setup_ui(self):
        main_widget = QWidget()
        main_layout = QVBoxLayout()
        
        # Create splitter for left/right panels
        splitter = QSplitter(Qt.Horizontal)
        
        # Left panel - controls
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        
        # Image upload section
        upload_group = QGroupBox("Upload Person Image")
        upload_layout = QVBoxLayout()
        
        self.image_label = QLabel("No image selected")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(200)
        self.image_label.setStyleSheet("border: 1px dashed #aaa;")
        
        self.btn_upload = QPushButton("Select Image")
        self.btn_upload.clicked.connect(self.select_image)
        
        upload_layout.addWidget(self.image_label)
        upload_layout.addWidget(self.btn_upload)
        upload_group.setLayout(upload_layout)
        
        # Search options
        options_group = QGroupBox("Search Options")
        options_layout = QVBoxLayout()
        
        self.radio_camera = QRadioButton("Live Camera Search")
        self.radio_camera.setChecked(True)
        self.radio_video = QRadioButton("Video File Search")
        
        self.btn_video_select = QPushButton("Select Video File")
        self.btn_video_select.clicked.connect(self.select_video)
        self.btn_video_select.setEnabled(False)
        
        options_layout.addWidget(self.radio_camera)
        options_layout.addWidget(self.radio_video)
        options_layout.addWidget(self.btn_video_select)
        options_group.setLayout(options_layout)
        
        # Connect radio buttons
        self.radio_camera.toggled.connect(lambda: self.btn_video_select.setEnabled(False))
        self.radio_video.toggled.connect(lambda: self.btn_video_select.setEnabled(True))
        
        # Action buttons
        self.btn_start = QPushButton("Start Search")
        self.btn_start.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_start.clicked.connect(self.start_search)
        
        self.btn_stop = QPushButton("Stop Search")
        self.btn_stop.setStyleSheet("background-color: #f44336; color: white;")
        self.btn_stop.clicked.connect(self.stop_search)
        self.btn_stop.setEnabled(False)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        
        left_layout.addWidget(upload_group)
        left_layout.addWidget(options_group)
        left_layout.addWidget(self.btn_start)
        left_layout.addWidget(self.btn_stop)
        left_layout.addWidget(self.progress_bar)
        left_layout.addStretch()
        
        left_panel.setLayout(left_layout)
        
        # Right panel - video display and results
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        
        # Video display
        self.video_label = QLabel("Video display will appear here")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumHeight(400)
        self.video_label.setStyleSheet("border: 1px solid #aaa; background-color: #f0f0f0;")
        
        # Results section
        results_group = QGroupBox("Search Results")
        results_layout = QVBoxLayout()
        
        self.results_list = QListWidget()
        self.results_list.itemClicked.connect(self.show_result_details)
        
        self.result_details = QLabel("Select a result to see details")
        self.result_details.setWordWrap(True)
        self.result_details.setStyleSheet("padding: 10px; background-color: #f9f9f9;")
        
        results_layout.addWidget(self.results_list)
        results_layout.addWidget(self.result_details)
        results_group.setLayout(results_layout)
        
        right_layout.addWidget(self.video_label)
        right_layout.addWidget(results_group)
        
        right_panel.setLayout(right_layout)
        
        # Add panels to splitter
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([300, 700])
        
        main_layout.addWidget(splitter)
        main_widget.setLayout(main_layout)
        self.setCentralWidget(main_widget)
        
        # Timer for camera feed
        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self.update_camera_frame)
    
    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Person Image", "", 
            "Image Files (*.png *.jpg *.jpeg)"
        )
        
        if file_path:
            self.query_image_path = file_path
            pixmap = QPixmap(file_path)
            if not pixmap.isNull():
                self.image_label.setPixmap(
                    pixmap.scaled(self.image_label.width(), 
                                 self.image_label.height(),
                                 Qt.KeepAspectRatio, 
                                 Qt.SmoothTransformation)
                )
                
                # Register the person
                self.register_person(file_path)
    
    def register_person(self, image_path):
        try:
            if not self.detector or not self.reid_extractor:
                self.initialize_models()
                
            img = cv2.imread(image_path)
            if img is None:
                QMessageBox.warning(self, "Image Error", "Could not read the image file")
                return
                
            detections = self.detector.detect(img)
            if len(detections) == 0:
                QMessageBox.warning(self, "Detection Error", "No person detected in the image")
                return
                
            # Get largest detection
            main_det = max(detections, key=lambda d: (d[2]-d[0])*(d[3]-d[1]))
            x1, y1, x2, y2, conf, _ = main_det
            crop = img[int(y1):int(y2), int(x1):int(x2)]
            
            # Extract features
            self.query_features = self.reid_extractor.extract(crop)
            
            QMessageBox.information(self, "Registration", "Person registered successfully!")
        except Exception as e:
            QMessageBox.critical(self, "Registration Error", f"Failed to register person: {str(e)}")
    
    def select_video(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "", 
            "Video Files (*.mp4 *.avi *.mov)"
        )
        
        if file_path:
            self.video_path = file_path
    
    def start_search(self):
        if not self.query_features:
            QMessageBox.warning(self, "Search Error", "Please upload and register a person first")
            return
            
        if self.radio_video.isChecked() and not self.video_path:
            QMessageBox.warning(self, "Search Error", "Please select a video file first")
            return
            
        # Clear previous results
        self.results_list.clear()
        self.result_details.setText("Search in progress...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        
        # Start processing
        if self.radio_camera.isChecked():
            # Start camera processing
            self.start_camera_search()
        else:
            # Start video file processing
            self.start_video_search()
    
    def start_camera_search(self):
        # Start camera feed
        self.camera_timer.start(30)  # ~30 FPS
        
        # Create video processor for camera (source 0 = default camera)
        self.video_processor = VideoProcessor(
            self.detector, self.reid_extractor, self.tracker, self.query_features
        )
        self.video_processor.update_frame.connect(self.update_video_display)
        self.video_processor.search_complete.connect(self.search_completed)
        self.video_processor.progress_updated.connect(self.update_progress)
        
        # Start processing in a separate thread
        self.video_thread = Thread(target=self.video_processor.process_video, args=(0,))
        self.video_thread.daemon = True
        self.video_thread.start()
    
    def start_video_search(self):
        # Create video processor for video file
        self.video_processor = VideoProcessor(
            self.detector, self.reid_extractor, self.tracker, self.query_features
        )
        self.video_processor.update_frame.connect(self.update_video_display)
        self.video_processor.search_complete.connect(self.search_completed)
        self.video_processor.progress_updated.connect(self.update_progress)
        
        # Start processing in a separate thread
        self.video_thread = Thread(target=self.video_processor.process_video, args=(self.video_path,))
        self.video_thread.daemon = True
        self.video_thread.start()
    
    def stop_search(self):
        if self.video_processor:
            self.video_processor.stop()
        
        if self.camera_timer.isActive():
            self.camera_timer.stop()
        
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
    
    def update_camera_frame(self):
        if not hasattr(self, 'camera') or not self.camera.isOpened():
            self.camera = cv2.VideoCapture(0)
        
        ret, frame = self.camera.read()
        if ret:
            self.display_frame(frame)
    
    def update_video_display(self, frame):
        self.display_frame(frame)
    
    def display_frame(self, frame):
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w
        qt_image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale pixmap to fit label while maintaining aspect ratio
        self.video_label.setPixmap(
            pixmap.scaled(self.video_label.width(), 
                         self.video_label.height(),
                         Qt.KeepAspectRatio, 
                         Qt.SmoothTransformation)
        )
    
    def update_progress(self, value):
        self.progress_bar.setValue(value)
    
    def search_completed(self, results):
        self.stop_search()
        self.progress_bar.setVisible(False)
        
        if not results:
            self.result_details.setText("No matches found")
            return
        
        # Add results to list
        for i, result in enumerate(results):
            self.results_list.addItem(f"Match {i+1}: Frame {result['frame']} (Similarity: {result['similarity']:.2f})")
        
        # Show first result details
        if self.results_list.count() > 0:
            self.show_result_details(self.results_list.item(0))
    
    def show_result_details(self, item):
        if not item:
            return
            
        index = self.results_list.row(item)
        result = self.video_processor.results[index]
        
        details = f"""
        <b>Match Details:</b>
        <ul>
            <li><b>Frame Number:</b> {result['frame']}</li>
            <li><b>Track ID:</b> {result['track_id']}</li>
            <li><b>Similarity:</b> {result['similarity']:.4f}</li>
            <li><b>Position:</b> {self.get_position_description(result['position'])}</li>
            <li><b>Distance Metric:</b> {result['position']['distance_metric']:.4f}</li>
        </ul>
        """
        self.result_details.setText(details)
    
    def get_position_description(self, position):
        desc = []
        if position['is_near_edge']:
            desc.append("near edge")
        if position['is_far']:
            desc.append("far away")
        return ", ".join(desc) if desc else "center"
    
    def closeEvent(self, event):
        self.stop_search()
        if hasattr(self, 'camera') and self.camera.isOpened():
            self.camera.release()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle("Fusion")
    
    window = PersonSearchApp()
    window.show()
    sys.exit(app.exec_())