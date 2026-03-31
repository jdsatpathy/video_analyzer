from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
from ultralytics import YOLO
from PIL import Image, ImageGrab
import cv2
import time
import os
import json
import threading
from datetime import datetime
from collections import deque
from pyhocon import ConfigFactory
import psutil
import requests

# Load configuration
config_path = "config.hocon"
if os.path.exists(config_path):
    config = ConfigFactory.parse_file(config_path)
    model_name = config.get_string("model_name")
    intruder_list = config.get_list("intruder_list", ["dog", "bird", "cat"])
    video_quality = config.get_string("video_quality", "medium")
    telegram_token = config.get_string("telegram_token", "")
    telegram_chat_id = config.get_string("telegram_chat_id", "")
else:
    model_name = "Salesforce/blip-image-captioning-base"
    intruder_list = []
    video_quality = "medium"
    telegram_token = ""
    telegram_chat_id = ""

# Determine model type and load
is_yolo = "yolo" in model_name.lower()
processor = None
model = None

if is_yolo:
    print(f"Loading YOLO model: {model_name}")
    model = YOLO(model_name)
else:
    print(f"Loading BLIP model: {model_name}")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)

def analyze_image(image_pil):
    """Run inference (BLIP or YOLO) on a PIL image and return (results_string, raw_results)."""
    if is_yolo:
        results = model(image_pil)
        # Summary of detections
        detections = []
        for r in results:
            for c in r.boxes.cls:
                detections.append(model.names[int(c)])
        
        counts = {}
        for d in detections:
            counts[d] = counts.get(d, 0) + 1
        
        summary = ", ".join([f"{v}x {k}" for k, v in counts.items()]) if counts else "No objects detected"
        return summary, results
    else:
        inputs = processor(images=image_pil, text="A picture of", return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption, None

class VideoRecorder:
    """Handles event-based video recording with pre/post-motion buffers."""
    def __init__(self, output_dir="recordings", quality="medium", pre_buffer_seconds=5, post_buffer_seconds=5, max_segment_seconds=60):
        self.output_dir = output_dir
        self.quality = quality.lower()
        self.pre_buffer_seconds = pre_buffer_seconds
        self.post_buffer_seconds = post_buffer_seconds
        self.max_segment_seconds = max_segment_seconds
        
        self.writer = None
        self.filename = ""
        self.is_recording = False
        self.segment_start_time = 0
        self.last_motion_time = 0
        
        self.buffer = deque()
        self.target_width = None
        self.target_height = None
        self.fps = None
        
        # Resolution mapping
        self.resolutions = {
            "low": (640, 480),
            "medium": (1280, 720),
            "high": (1920, 1080)
        }
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Created recordings directory: {self.output_dir}")

    def _open_writer(self, cap):
        """Internal helper to initialize the VideoWriter."""
        if self.target_width is None:
            res = self.resolutions.get(self.quality, (1280, 720))
            self.target_width, self.target_height = res
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            # Initialize buffer size based on actual FPS
            maxlen = int(self.fps * self.pre_buffer_seconds)
            self.buffer = deque(maxlen=maxlen)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(self.output_dir, f"event_{timestamp}.mp4")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(self.filename, fourcc, self.fps, (self.target_width, self.target_height))
        self.segment_start_time = time.time()
        print(f"Event recording started: {self.filename}")

    def write(self, frame, cap, motion_detected):
        """Processes a frame, capturing 5s before and after motion."""
        # 1. Resize frame to target resolution
        h, w = frame.shape[:2]
        if self.target_width is None:
            res = self.resolutions.get(self.quality, (1280, 720))
            self.target_width, self.target_height = res
            self.fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
            maxlen = int(self.fps * self.pre_buffer_seconds)
            self.buffer = deque(maxlen=maxlen)

        if w != self.target_width or h != self.target_height:
            frame = cv2.resize(frame, (self.target_width, self.target_height))

        # 2. Update buffer
        self.buffer.append(frame)

        # 3. Handle motion trigger
        current_time = time.time()
        if motion_detected:
            self.last_motion_time = current_time
            if not self.is_recording:
                self.is_recording = True
                self._open_writer(cap)
                # Flush pre-buffer to the new file
                print(f"Motion detected - flushing {len(self.buffer)} frames from pre-buffer.")
                for f in self.buffer:
                    self.writer.write(f)

        # 4. Handle recording lifecycle
        if self.is_recording:
            # Check for segment limit
            if current_time - self.segment_start_time > self.max_segment_seconds:
                print(f"Segment limit reached ({self.max_segment_seconds}s) - splitting video.")
                self.stop()
                self._open_writer(cap)
                # Note: We don't need to flush the pre-buffer here because we are 
                # in a continuous stream.
            
            self.writer.write(frame)
            
            # Check for event end (5s cooldown)
            if current_time - self.last_motion_time > self.post_buffer_seconds:
                self.stop()
                self.is_recording = False
                print(f"Event ended - saving video.")

    def stop(self):
        """Finalizes the recording."""
        if self.writer:
            self.writer.release()
            print(f"Recording saved: {self.filename}")
            self.writer = None

def has_frame_changed(prev_frame, curr_frame, threshold=2.0):
    """Compares two grayscale frames and returns True if the mean difference exceeds threshold."""
    if prev_frame is None:
        return True
    diff = cv2.absdiff(prev_frame, curr_frame)
    mean_diff = cv2.mean(diff)[0]
    return mean_diff > threshold




def send_telegram_notification(photo_path, message):
    """Sends a photo and description to the configured Telegram chat."""
    if not telegram_token or not telegram_chat_id:
        return
    
    url = f"https://api.telegram.org/bot{telegram_token}/sendPhoto"
    try:
        with open(photo_path, 'rb') as photo:
            payload = {
                'chat_id': telegram_chat_id,
                'caption': message
            }
            files = {'photo': photo}
            response = requests.post(url, data=payload, files=files, timeout=10)
            if response.status_code == 200:
                print(f"Telegram notification sent for {photo_path}")
            else:
                # Log the full response to help the user debug (e.g., chat_id issues)
                print(f"Failed to send Telegram notification. Status: {response.status_code}, Response: {response.text}")
    except Exception as e:
        print(f"Error sending Telegram notification: {e}")


def save_snapshot_worker(frame, filename, metadata_timestamp, caption, output_dir):
    """Background worker to save a snapshot without blocking inference."""
    # Save locally (we now rely on 'Best View' for Telegram alerts)
    cv2.imwrite(filename, frame)
    print(f"Async snapshot saved: {filename}")

def get_memory_usage():
    """Returns the current Resident Set Size (RSS) memory of the process in MB."""
    process = psutil.Process(os.getpid())
    mem_bytes = process.memory_info().rss
    return mem_bytes / (1024 * 1024)


def select_best_view_worker(frames, intruder_names, output_dir):
    """Analyses a buffer of frames to find the one with the highest confidence detection."""
    print(f"Starting 'Best View' analysis on {len(frames)} frames...")
    best_frame = None
    max_conf = -1.0
    best_results = None
    
    # Sample frames to save time (e.g., check every 5th frame for a 50-frame buffer)
    sample_rate = max(1, len(frames) // 10)
    sampled_frames = list(frames)[::sample_rate]
    
    for f in sampled_frames:
        # Run inference
        f_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(f_rgb)
        
        # We use a lower-overhead call here
        results = model(pil_img, verbose=False)
        
        for r in results:
            for box in r.boxes:
                name = model.names[int(box.cls[0])]
                if name in intruder_list:
                    conf = float(box.conf[0])
                    if conf > max_conf:
                        max_conf = conf
                        best_frame = f.copy()
                        best_results = results

    if best_frame is not None:
        best_view_dir = "snapshots"
        if not os.path.exists(best_view_dir):
            os.makedirs(best_view_dir)
            
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fn = os.path.join(best_view_dir, f"intruder_best_view_{ts}.jpg")
        
        # Plot detections on the best frame
        plot_frame = best_results[0].plot()
        cv2.imwrite(fn, plot_frame)
        print(f"Best view found with confidence {max_conf:.2f}: {fn}")
        
        # Send to Telegram
        send_telegram_notification(fn, f"Best View Capture! Intruder: {intruder_names} (Conf: {max_conf:.2f})")
    else:
        print("No high-confidence intruder found in the 5-second buffer analysis.")


def read_camera_video(camera_index: int = 0, interval_seconds: float = 1.0, snapshots_dir: str = "snapshots"):
    """
    Capture frames from the default camera, run inference in a background thread,
    and display results overlaid on the live video.
    Snapshots are only saved when an intruder is detected.
    """
    if not os.path.exists(snapshots_dir):
        os.makedirs(snapshots_dir)
        print(f"Created snapshots directory: {snapshots_dir}")

    # Initialize the video capture object for the specified camera index
    cap = cv2.VideoCapture(camera_index)
    
    # Always use high resolution (1080p) for optimal analysis
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    
    if not cap.isOpened():
        print(f"Error: Could not open camera at index {camera_index}.")
        return

    print("Camera opened. Press 'q' to quit.")
    
    # Initialize video recorder (Event-based)
    recorder = VideoRecorder(quality=video_quality)
    # The recorder will start/stop automatically based on motion

    # State for background worker
    state = {
        "caption": "Initializing...",
        "last_inference_time": 0.0,
        "is_processing": False,
        "filename": "",
        "last_results": None, # Latest YOLO detection results
        "last_inference_start_time": "", # Timestamp when the latest analysis started
        "last_gray_frame": None, # Previous frame in grayscale for change detection
        "frame_changed": False, # Flag to indicate if motion is currently detected
        "last_alarm_time": 0.0, # Time when the last intruder alarm was triggered
        "last_intruder_snapshot_time": 0.0, # Cooldown for high-priority snapshots
        "last_best_view_send_time": 0.0, # 1-minute cooldown for "Best View" Telegram alerts
        "last_resource_check_time": 0.0, # Cooldown for memory/CPU logs
        "intruder_detected": False, # Flag for visual feedback
        "intruder_names": "", # Names of detected intruders for the alarm loop
        "camera_running": True, # Flag to stop the alarm thread when camera closes
        "analysis_buffer": deque(maxlen=int(5.0 / interval_seconds)) # 5-second buffer
    }


    def background_analysis(frame_to_analyze, start_time_str):
        state["is_processing"] = True
        try:
            # Prepare image for analysis
            frame_rgb = cv2.cvtColor(frame_to_analyze, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # Run inference
            new_caption, results = analyze_image(pil_image)
            state["caption"] = f"[{start_time_str}] {new_caption}"
            state["last_inference_start_time"] = start_time_str
            
            current_intruders = []
            if is_yolo and results:
                # Update the results for live overlay
                state["last_results"] = results
                
                # Check for intruders
                for r in results:
                    for c in r.boxes.cls:
                        name = model.names[int(c)]
                        if name in intruder_list:
                            current_intruders.append(name)
                
                if current_intruders:
                    state["intruder_detected"] = True
                    state["intruder_names"] = ", ".join(list(set(current_intruders)))
                    
                    # 1. Reactive Alarm Trigger (one-shot with cooldown)
                    current_time = time.time()
                    if current_time - state["last_alarm_time"] > 5:
                        state["last_alarm_time"] = current_time
                        names = state["intruder_names"]
                        # Spawn a one-shot alarm thread
                        threading.Thread(
                            target=lambda n=names: os.system(f"afplay alert_sound.mp3 & say 'Alert! {n} detected' &")
                        ).start()
                        print(f"Reactive alarm triggered for: {names}")
                    
                    # 2. "Best View" Telegram Alert (1-minute cooldown)
                    if current_time - state["last_best_view_send_time"] > 60:
                        state["last_best_view_send_time"] = current_time
                        # Copy buffer for background analysis
                        buffer_snapshot = list(state["analysis_buffer"])
                        threading.Thread(
                            target=select_best_view_worker, 
                            args=(buffer_snapshot, state["intruder_names"], snapshots_dir)
                        ).start()
                else:
                    state["intruder_detected"] = False
                    state["intruder_names"] = ""
            
            # --- Saving Logic ---
            if is_yolo and results:
                # Save the plotted frame (standard YOLO output)
                save_frame = results[0].plot()
            else:
                # For BLIP, still use text overlay on saved frames
                save_frame = frame_to_analyze.copy()
                cv2.putText(
                    save_frame, new_caption,
                    org=(10, 30),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.8,
                    color=(0, 255, 0),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
            
            # Intruder Snapshot: only save when intruder detected, with a 10-second cooldown
            current_time = time.time()
            if current_intruders and (current_time - state["last_intruder_snapshot_time"] > 10):
                state["last_intruder_snapshot_time"] = current_time
                ts_full = datetime.now().strftime("%Y%m%d_%H%M%S")
                intruder_fn = os.path.join(snapshots_dir, f"intruder_{ts_full}.jpg")
                # Spawn async save thread so inference is not blocked
                snap_thread = threading.Thread(
                    target=save_snapshot_worker, 
                    args=(save_frame.copy(), intruder_fn, ts_full, new_caption, snapshots_dir)
                )
                snap_thread.daemon = True
                snap_thread.start()
                print(f"Intruder detected! Spawning async snapshot thread for {intruder_fn}")
        finally:
            state["is_processing"] = False
            state["last_inference_time"] = time.time()

    while True:
        # ret (Boolean): This is short for "return value." It is True if the camera successfully captured a frame and False if it failed (e.g., if the camera is unplugged or busy). In your code, if not ret: break handles the case where the stream ends or fails.
        # frame (NumPy Array): This is the actual image data. It's stored as a multi-dimensional array (ndarray) of pixels. The shape 
        # (720, 1280, 3)
        #  means:
        # 720: Height in pixels.
        # 1280: Width in pixels.
        # 3: Color channels (Blue, Green, Red).
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()
        
        # Resource Monitoring: Log memory usage every 5 seconds
        if current_time - state["last_resource_check_time"] > 5.0:
            state["last_resource_check_time"] = current_time
            mem_mb = get_memory_usage()
            print(f"[RESOURCE] Memory Usage: {mem_mb:.2f} MB")

        # Check for frame change (motion detection)
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Apply a bit of blur to reduce noise
        gray_frame = cv2.GaussianBlur(gray_frame, (21, 21), 0)
        
        state["frame_changed"] = has_frame_changed(state["last_gray_frame"], gray_frame)
        
        # Check if it's time to start a new analysis
        # Only start if motion is detected AND interval has passed
        if not state["is_processing"] and state["frame_changed"] and (current_time - state["last_inference_time"] >= interval_seconds):
            state["last_gray_frame"] = gray_frame
            # Start background thread with a copy of the current frame and current timestamp
            start_ts = datetime.now().strftime("%H:%M:%S")
            worker = threading.Thread(target=background_analysis, args=(frame.copy(), start_ts))
            worker.daemon = True
            worker.start()

        # Always overlay information on the live stream
        display_frame = frame.copy()
        
        if is_yolo:
            if state["last_results"] is not None:
                # Draw boxes from the latest results on the current live frame
                for r in state["last_results"]:
                    for box in r.boxes:
                        # Get coordinates
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        label = model.names[int(box.cls[0])]
                        conf = float(box.conf[0])
                        
                        # Draw rectangle and label
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(
                            display_frame, f"{label} {conf:.2f}",
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                        )
                
                # Show the start time of the latest successful analysis (top-left in green)
                cv2.putText(
                    display_frame, f"Analysis Start: {state['last_inference_start_time']}",
                    org=(10, 30),
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.6,
                    color=(0, 255, 0),
                    thickness=2,
                    lineType=cv2.LINE_AA,
                )
        else:
            # For BLIP, overlay the current caption on the live stream
            cv2.putText(
                display_frame, state["caption"],
                org=(10, 30),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6,
                color=(0, 255, 0) if not state["is_processing"] else (0, 255, 255),
                thickness=1,
                lineType=cv2.LINE_AA,
            )
        
        # Indicate frame change (top-left below analysis time or above it)
        if state["frame_changed"]:
            cv2.putText(
                display_frame, "MOTION DETECTED",
                org=(10, 60),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6,
                color=(0, 255, 0),
                thickness=2,
                lineType=cv2.LINE_AA,
            )
        
        # Indicate intruder alarm (centered or below motion)
        if state.get("intruder_detected"):
            cv2.putText(
                display_frame, "INTRUDER ALERT!",
                org=(10, 100),
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=1.0,
                color=(0, 0, 255), # Red for alarm
                thickness=3,
                lineType=cv2.LINE_AA,
            )
        
        # Add a real-time clock overlay to the frame (top-right corner)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            display_frame, now_str,
            org=(display_frame.shape[1] - 250, 30),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.6,
            color=(255, 255, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )
        
        # Add current frame to analysis buffer
        state["analysis_buffer"].append(frame.copy())
        
        # Process the frame via recorder (handles buffering and motion triggers)
        recorder.write(display_frame, cap, state["frame_changed"])
        
        cv2.imshow("Video Analyzer (Smooth)", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    state["camera_running"] = False
    recorder.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Start the camera monitoring loop
    # Snapshots are only saved on intruder detection (10s cooldown) and Best View (60s cooldown)
    read_camera_video(interval_seconds=0.1)