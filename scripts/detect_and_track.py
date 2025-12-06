import cv2
from ultralytics import YOLO
import supervision as sv
import numpy as np
import os

# 1. Define Paths and Model
# Note: Ensure you have a video file named 'input_video.mp4' in your 'videos' folder.
VIDEO_PATH = os.path.join("videos", "input_video.mp4")
OUTPUT_PATH = os.path.join("videos", "output_video.mp4")

# Load a pre-trained YOLOv8 model (small and fast)
# We will use a model that has been trained on the COCO dataset, which includes 'person' and 'sports ball'.
model = YOLO('yolov8n.pt')
# --- NEW GLOBAL VARIABLES FOR POSSESSION TRACKING ---
# Stores the tracker_id of the player who currently has possession
current_possessing_player_id = None 
# Stores the number of consecutive frames the new closest player has been closest
possession_frame_buffer = 0 
# Define the number of frames a player must be closest before possession is assigned
POSSESSION_THRESHOLD = 5 


# 2. Define Annotators and Classes
# Setup the Bounding Box Annotator
box_annotator = sv.BoxAnnotator(
    thickness=2
)

# Setup the Label Annotator (Handles text scale and thickness)
label_annotator = sv.LabelAnnotator(
    text_scale=0.5,
    text_thickness=1 
)

# We are only interested in detecting players and the ball.
# COCO dataset class IDs: 0 is 'person', 32 is 'sports ball'
TARGET_CLASSES = [0, 32] 
CLASS_NAMES_DICT = model.names

# Helper function to calculate Euclidean distance
def calculate_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """Calculates the Euclidean distance between two 2D points."""
    return np.linalg.norm(point1 - point2)

# --- NEW HELPER FUNCTION FOR CENTER CALCULATION ---
def get_center_point(xyxy_box: np.ndarray) -> np.ndarray:
    """Calculates the center point [x_center, y_center] from a single [x_min, y_min, x_max, y_max] box."""
    # x_min, y_min, x_max, y_max
    x_center = (xyxy_box[0] + xyxy_box[2]) / 2
    y_center = (xyxy_box[1] + xyxy_box[3]) / 2
    # Returns the center point as a NumPy array for use with calculate_distance
    return np.array([x_center, y_center]) 
# ----------------------------------------------------

print(f"Loaded Model Classes: {CLASS_NAMES_DICT}")

# 3. Define the Frame Processing Function
# This function runs for every frame of the video
def process_frame(frame: np.ndarray, index: int) -> np.ndarray:
    # Declare global variables to be modified inside this function
    global current_possessing_player_id, possession_frame_buffer
    # Run tracking on the frame. 'persist=True' keeps track IDs between frames.
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0, 32])[0]

    # Convert results to Supervision Detections format
    detections = sv.Detections.from_ultralytics(results)

    # Filter detections to only include 'person' (0) and 'sports ball' (32)
    detections = detections[np.isin(detections.class_id, TARGET_CLASSES)]
    
    # --- NEW POSSESSION LOGIC START (with Buffer) ---
    
    # Separate players and ball detections
    player_detections = detections[detections.class_id == 0]     # Class ID 0 is 'person'
    ball_detections = detections[detections.class_id == 32]      # Class ID 32 is 'sports ball'

    closest_player_id_current_frame = None
    min_distance = float('inf')

    # 1. Find the closest player in the current frame
    # Note: Added check for ball and tracker_id existence
    if len(ball_detections) == 1 and player_detections.tracker_id is not None:
        ball_center = get_center_point(ball_detections.xyxy[0]) 

        for player_index in range(len(player_detections)):
            player_center = get_center_point(player_detections.xyxy[player_index])
            distance = calculate_distance(ball_center, player_center)

            if distance < min_distance:
                min_distance = distance
                # Track the closest player ID for the current frame
                closest_player_id_current_frame = player_detections.tracker_id[player_index]

    
    # 2. Implement the Possession Buffer Logic
    if closest_player_id_current_frame is None:
        # If no ball or no tracker IDs, maintain status quo but reset buffer
        possession_frame_buffer = 0
        
    elif closest_player_id_current_frame == current_possessing_player_id:
        # If the closest player is the same as the current possessor, reset buffer
        possession_frame_buffer = 0

    elif closest_player_id_current_frame is not None:
        # A NEW player is closest, start/increment the buffer
        possession_frame_buffer += 1

    
    # 3. Check if the buffer threshold is met to switch possession
    if possession_frame_buffer >= POSSESSION_THRESHOLD:
        current_possessing_player_id = closest_player_id_current_frame
        possession_frame_buffer = 0 # Reset buffer after switching
    
    # The ID used for labeling is the one stored globally
    player_for_labeling = current_possessing_player_id
    
    # --- POSSESSION LOGIC END ---

    # Prepare labels for the annotator
    labels = []
    # Ensure tracker_id exists before zipping (if tracking fails, it might be None)
    if detections.tracker_id is not None:
        for class_id, tracker_id in zip(detections.class_id, detections.tracker_id):
            # Default label format
            label = f"#{tracker_id} {CLASS_NAMES_DICT[class_id]}"
            
            # Check if this object is the possessing player (using the buffered ID)
            if tracker_id == player_for_labeling:
                label = f"🏀 POSS: #{tracker_id}"
                
            labels.append(label)
    else:
         # Fallback if tracking didn't assign IDs (no labels with ID)
        labels = [CLASS_NAMES_DICT[class_id] for class_id in detections.class_id]

    # Annotate the frame with bounding boxes
    annotated_frame = box_annotator.annotate(
        scene=frame.copy(), 
        detections=detections,
    )
    # Annotate the frame with labels
    annotated_frame = label_annotator.annotate(
        scene=annotated_frame, 
        detections=detections, 
        labels=labels
    )
    
    return annotated_frame

# 4. Process the Video using OpenCV VideoWriter
video_info = sv.VideoInfo.from_video_path(video_path=VIDEO_PATH)

# Define the video writer object with the reliable MJPG codec
fourcc = cv2.VideoWriter_fourcc(*'MJPG') # Use MJPG codec for best compatibility
video_writer = cv2.VideoWriter(
    OUTPUT_PATH, 
    fourcc, 
    video_info.fps, 
    video_info.resolution_wh
)

# 5. Loop through the video frames manually
print(f"Processing video: {VIDEO_PATH}")
cap = cv2.VideoCapture(VIDEO_PATH)
frame_index = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break # End of video reached

    # Process the frame using the existing function
    annotated_frame = process_frame(frame, frame_index)
    
    # Write the annotated frame to the output video file
    video_writer.write(annotated_frame)
    
    frame_index += 1

# Release resources
cap.release()
video_writer.release()
print("Video processing done. Output saved to:", OUTPUT_PATH)