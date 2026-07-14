# Vision Object Memory

Real-time object recognition on Raspberry Pi using YOLOv8 and MobileNetV2 embeddings.

## Overview

This system uses a camera to capture images of objects, builds a visual memory database using deep learning embeddings, and then continuously monitors the camera feed to recognize and count previously registered items. Perfect for inventory tracking, object identification, or learning projects.

## Features

- **Object Registration**: Capture multiple reference images of items using physical buttons
- **Real-time Recognition**: Continuously classify objects in the camera view
- **Multi-object Tracking**: Track counts of different items as they're detected
- **Visual Debugging**: Saves annotated images showing detected objects and confidence scores
- **Thread-safe Design**: Concurrent camera access and classification with proper locking
- **Confidence Scoring**: Uses similarity thresholds and margin checks to ensure accurate matches

## Hardware Requirements

- Raspberry Pi (tested on models with GPIO support)
- Raspberry Pi Camera Module
- **4 push buttons** (connected to GPIO pins 4, 18, 12, 26) - **REQUIRED**
- **4 LEDs** (connected to GPIO pins 17, 27, 13, 21) - **REQUIRED**
- Appropriate resistors for LEDs and buttons

**Important**: The code requires all 4 buttons and LEDs to be physically connected. All buttons perform the same function (capturing reference images during registration), but the code initializes all GPIO pins at startup and will fail if hardware is not connected. To use fewer buttons, you would need to modify the GPIO initialization section in [main.py](main.py:51-63).

### GPIO Pin Mapping

| Color  | Button GPIO | LED GPIO |
|--------|-------------|----------|
| Green  | 4           | 17       |
| Red    | 18          | 27       |
| Yellow | 12          | 13       |
| Blue   | 26          | 21       |

## Software Dependencies

Install required packages using:

```bash
pip install -r requirements.txt
```

Dependencies include:
- PyTorch
- torchvision
- OpenCV (cv2)
- Ultralytics YOLO
- Picamera2
- gpiozero
- Pillow

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd vision-object-memory
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the YOLOv8 model (happens automatically on first run):
```bash
# The script will download yolov8n.pt on first execution
```

4. Run the system:
```bash
python main.py
```

## Usage

### Initial Setup

When you start the program, it will:
1. Initialize the camera (2-second warmup)
2. Load the YOLO and MobileNetV2 models
3. Rebuild any existing reference embeddings from the `photos/` directory
4. Start the classification loop in the background

### Registering Objects

1. Type `add` at the command prompt
2. Enter a name for the item (e.g., "blue_wallet", "coffee_mug")
3. Press any of the four colored buttons to capture reference images
   - **Note**: All 4 buttons perform the same function - they all capture a reference photo
   - Use any button for convenience; multiple buttons are available for easier access
4. The corresponding LED will light up during capture
5. Capture 3-5 images from different angles for best results
6. Type `stop` to exit registration mode

### Commands

- `add` - Start registration mode for a new item
- `stop` - Exit registration mode
- `list` - Show all registered items and their reference image counts
- `rebuild` - Rebuild embeddings from all saved photos
- `quit` - Exit the program

### How Recognition Works

Once registered, the system:
- Captures live images every 0.5 seconds
- Detects objects using YOLO
- Extracts feature embeddings using MobileNetV2
- Compares against all reference embeddings using cosine similarity
- Reports matches that exceed the similarity threshold (0.80) with sufficient margin (0.05)
- Increments counters for each unique item detected

## Directory Structure

```
vision-object-memory/
├── main.py              # Main application
├── requirements.txt     # Python dependencies
├── photos/             # Reference images (item_name_N.jpg)
├── debug/              # Annotated debug images with bounding boxes
├── live.jpg            # Current camera frame being classified
└── yolov8n.pt          # YOLO model (auto-downloaded)
```

## Configuration

Key parameters in [main.py](main.py):

- `SIMILARITY_THRESHOLD` (0.80) - Minimum cosine similarity for a match
- `MARGIN_THRESHOLD` (0.05) - Required difference between best and second-best match
- `CLASSIFICATION_INTERVAL_SECONDS` (0.5) - Time between classification attempts
- `CAMERA_WARMUP_SECONDS` (2.0) - Camera initialization delay

## How It Works

1. **Object Detection**: YOLO identifies objects and draws bounding boxes
2. **Feature Extraction**: The largest detected object is cropped and passed through MobileNetV2
3. **Embedding Generation**: The model generates a 1280-dimensional feature vector
4. **Similarity Matching**: Cosine similarity compares live embeddings against all references
5. **Scoring**: Combines average similarity (70%) and best match (30%)
6. **Thresholding**: Matches must exceed similarity and margin thresholds

## Troubleshooting

- **No object detected**: Ensure good lighting and clear object visibility
- **Poor recognition**: Capture more reference images from various angles
- **Camera errors**: Check camera connection and permissions
- **GPIO errors**: Verify pin connections and run with appropriate permissions


