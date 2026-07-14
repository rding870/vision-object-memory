from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import torch
import torch.nn.functional as F
from gpiozero import Button, LED
from picamera2 import Picamera2
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from ultralytics import YOLO

# ---------------- CONFIG ----------------

PHOTO_DIR = Path("photos")
DEBUG_DIR = Path("debug")
YOLO_MODEL_PATH = "yolov8n.pt"
LIVE_IMAGE_PATH = Path("live.jpg")

SIMILARITY_THRESHOLD = 0.80
MARGIN_THRESHOLD = 0.05
CLASSIFICATION_INTERVAL_SECONDS = 0.5
CAMERA_WARMUP_SECONDS = 2.0

GREEN_BUTTON, GREEN_LED = 4, 17
RED_BUTTON, RED_LED = 18, 27
YELLOW_BUTTON, YELLOW_LED = 12, 13
BLUE_BUTTON, BLUE_LED = 26, 21

PHOTO_DIR.mkdir(exist_ok=True)
DEBUG_DIR.mkdir(exist_ok=True)

# ---------------- MODELS ----------------

DEVICE = torch.device("cpu")
weights = MobileNet_V2_Weights.DEFAULT
feature_model = mobilenet_v2(weights=weights)
feature_model.classifier = torch.nn.Identity()
feature_model.eval().to(DEVICE)

preprocess = weights.transforms()
yolo = YOLO(YOLO_MODEL_PATH)

# ---------------- GPIO ----------------

green_button = Button(GREEN_BUTTON, pull_up=True, bounce_time=0.1)
green_led = LED(GREEN_LED)
red_button = Button(RED_BUTTON, pull_up=True, bounce_time=0.1)
red_led = LED(RED_LED)
yellow_button = Button(YELLOW_BUTTON, pull_up=True, bounce_time=0.1)
yellow_led = LED(YELLOW_LED)
blue_button = Button(BLUE_BUTTON, pull_up=True, bounce_time=0.1)
blue_led = LED(BLUE_LED)

BUTTONS = [green_button, red_button, yellow_button, blue_button]
LEDS = [green_led, red_led, yellow_led, blue_led]

# ---------------- CAMERA ----------------

camera = Picamera2()
camera.configure(camera.create_still_configuration(main={"format": "RGB888"}))
camera.start()
time.sleep(CAMERA_WARMUP_SECONDS)

# ---------------- SHARED STATE ----------------

# Maps an item name to a list of normalized embedding tensors.
item_to_embeddings: dict[str, list[torch.Tensor]] = {}
counters: dict[str, int] = {}
last_match: Optional[str] = None
current_item_name: Optional[str] = None
registration_mode = False
shutdown_event = threading.Event()

state_lock = threading.RLock()
camera_lock = threading.Lock()
model_lock = threading.Lock()

# ---------------- HELPERS ----------------


def sanitize_name(name: str) -> str:
    """Convert user input into a safe filename component."""
    cleaned = re.sub(r"\s+", "_", name.strip().lower())
    return re.sub(r"[^a-z0-9_-]", "", cleaned)


def parse_item_name(filename: str) -> Optional[str]:
    """Parse 'blue_wallet_3.jpg' into 'blue_wallet'."""
    match = re.fullmatch(r"(.+)_([0-9]+)\.jpg", filename, flags=re.IGNORECASE)
    return match.group(1) if match else None


def next_index_for_item(item_name: str) -> int:
    """Return one greater than the largest existing index for an item."""
    indices: list[int] = []
    pattern = re.compile(rf"^{re.escape(item_name)}_([0-9]+)\.jpg$", re.IGNORECASE)

    for path in PHOTO_DIR.iterdir():
        match = pattern.match(path.name)
        if match:
            indices.append(int(match.group(1)))

    return max(indices, default=0) + 1


def capture_image(path: Path) -> None:
    """Capture one image while preventing concurrent camera access."""
    with camera_lock:
        camera.capture_file(str(path))


def detect_main_object(image_path: Path):
    """Return the largest YOLO detection and all valid detections."""
    with model_lock:
        result = yolo(str(image_path), verbose=False)[0]

    if result.boxes is None or len(result.boxes) == 0:
        return None, []

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
        confidence = float(box.conf[0].cpu())
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        area = width * height

        if area > 0:
            detections.append(
                {
                    "box": (x1, y1, x2, y2),
                    "confidence": confidence,
                    "area": area,
                }
            )

    if not detections:
        return None, []

    return max(detections, key=lambda detection: detection["area"]), detections


def crop_main_object(image_path: Path, detection) -> Optional[cv2.typing.MatLike]:
    image = cv2.imread(str(image_path))
    if image is None or detection is None:
        return None

    height, width = image.shape[:2]
    x1, y1, x2, y2 = map(int, detection["box"])
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]
    return crop if crop.size else None


def save_debug_image(image_path: Path, detections, main, output_path: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        return

    for detection in detections:
        x1, y1, x2, y2 = map(int, detection["box"])
        color = (0, 0, 255) if detection is main else (0, 255, 0)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            f"{detection['confidence']:.2f}",
            (x1, max(y1 - 5, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
        )

    cv2.imwrite(str(output_path), image)


def encode_image_array(image) -> torch.Tensor:
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = preprocess(Image.fromarray(rgb_image)).unsqueeze(0).to(DEVICE)

    with model_lock, torch.inference_mode():
        embedding = feature_model(tensor)

    return F.normalize(embedding, p=2, dim=1).cpu()


def extract_embedding(image_path: Path, debug_name: Optional[str] = None) -> Optional[torch.Tensor]:
    main, detections = detect_main_object(image_path)
    if main is None:
        print(f"No object detected in {image_path}")
        return None

    if debug_name:
        save_debug_image(image_path, detections, main, DEBUG_DIR / debug_name)

    crop = crop_main_object(image_path, main)
    if crop is None:
        print(f"Could not crop a valid object from {image_path}")
        return None

    return encode_image_array(crop)

# ---------------- REFERENCES ----------------


def rebuild_reference_embeddings() -> None:
    """Rebuild the in-memory reference database from saved photos."""
    rebuilt: dict[str, list[torch.Tensor]] = {}

    for path in sorted(PHOTO_DIR.glob("*.jpg")):
        item_name = parse_item_name(path.name)
        if item_name is None:
            continue

        embedding = extract_embedding(path, debug_name=f"reference_{path.name}")
        if embedding is None:
            print(f"Skipping invalid reference: {path.name}")
            continue

        rebuilt.setdefault(item_name, []).append(embedding)

    with state_lock:
        item_to_embeddings.clear()
        item_to_embeddings.update(rebuilt)
        summary = {name: len(values) for name, values in item_to_embeddings.items()}

    print("Updated references:", summary)


def capture_reference(item_name: str) -> None:
    """Capture and add one reference without rebuilding every prior image."""
    safe_name = sanitize_name(item_name)
    if not safe_name:
        print("Invalid item name")
        return

    image_path = PHOTO_DIR / f"{safe_name}_{next_index_for_item(safe_name)}.jpg"
    capture_image(image_path)
    embedding = extract_embedding(image_path, debug_name=f"reference_{image_path.name}")

    if embedding is None:
        image_path.unlink(missing_ok=True)
        print("Reference was not saved because no clear object was detected.")
        return

    with state_lock:
        item_to_embeddings.setdefault(safe_name, []).append(embedding)
        count = len(item_to_embeddings[safe_name])

    print(f"Saved {image_path} ({count} reference image(s) for '{safe_name}')")

# ---------------- REGISTRATION ----------------


def set_registration_item() -> None:
    global current_item_name, registration_mode

    item_name = sanitize_name(input("Item name to register: "))
    if not item_name:
        print("Invalid item name. Registration cancelled.")
        return

    with state_lock:
        current_item_name = item_name
        registration_mode = True

    print(f"Registration mode ON for '{item_name}'. Press any button to capture.")


def stop_registration() -> None:
    global current_item_name, registration_mode

    with state_lock:
        registration_mode = False
        current_item_name = None

    print("Registration mode OFF")

# ---------------- BUTTON CALLBACKS ----------------


def handle_capture(button_name: str, led: LED) -> None:
    """Run expensive capture work outside gpiozero's callback thread."""
    def worker() -> None:
        led.on()
        try:
            with state_lock:
                item_name = current_item_name
                active = registration_mode

            if not active or item_name is None:
                print(f"[{button_name}] Registration mode is not active.")
                return

            print(f"[{button_name}] Capturing reference for '{item_name}'")
            capture_reference(item_name)
        except Exception as exc:
            print(f"Capture failed: {exc}")
        finally:
            led.off()

    threading.Thread(target=worker, daemon=True).start()


green_button.when_pressed = lambda: handle_capture("green", green_led)
red_button.when_pressed = lambda: handle_capture("red", red_led)
yellow_button.when_pressed = lambda: handle_capture("yellow", yellow_led)
blue_button.when_pressed = lambda: handle_capture("blue", blue_led)

# ---------------- LIVE CLASSIFICATION ----------------


def classify_live() -> None:
    global last_match

    with state_lock:
        current_references = {
            name: list(embeddings) for name, embeddings in item_to_embeddings.items()
        }

    if not current_references:
        return

    capture_image(LIVE_IMAGE_PATH)
    live_embedding = extract_embedding(LIVE_IMAGE_PATH, debug_name="live.jpg")
    if live_embedding is None:
        return

    scores: dict[str, float] = {}
    for item_name, reference_embeddings in current_references.items():
        if not reference_embeddings:
            continue

        similarities = [
            float(F.cosine_similarity(live_embedding, reference, dim=1).item())
            for reference in reference_embeddings
        ]
        average_score = sum(similarities) / len(similarities)
        best_score = max(similarities)
        scores[item_name] = 0.7 * average_score + 0.3 * best_score

    if not scores:
        return

    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    best_match, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = best_score - second_score

    if best_score < SIMILARITY_THRESHOLD or margin < MARGIN_THRESHOLD:
        if last_match is not None:
            print(f"UNKNOWN | best={best_match} score={best_score:.3f} margin={margin:.3f}")
        last_match = None
        return

    if best_match != last_match:
        with state_lock:
            counters[best_match] = counters.get(best_match, 0) + 1
            current_counts = dict(counters)

        print(
            f"Matched: {best_match} score={best_score:.3f} "
            f"margin={margin:.3f} | counts={current_counts}"
        )

    last_match = best_match


def classification_loop() -> None:
    while not shutdown_event.is_set():
        try:
            with state_lock:
                active_registration = registration_mode

            if not active_registration:
                classify_live()
        except Exception as exc:
            print(f"Classification error: {exc}")

        shutdown_event.wait(CLASSIFICATION_INTERVAL_SECONDS)

# ---------------- COMMAND LOOP ----------------


def command_loop() -> None:
    while not shutdown_event.is_set():
        try:
            command = input("\nCommand (add / stop / list / rebuild / quit): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            command = "quit"

        if command == "add":
            set_registration_item()
        elif command == "stop":
            stop_registration()
        elif command == "list":
            with state_lock:
                summary = {name: len(values) for name, values in item_to_embeddings.items()}
            print("Registered items:", summary)
        elif command == "rebuild":
            rebuild_reference_embeddings()
        elif command == "quit":
            shutdown_event.set()
        else:
            print("Unknown command")

# ---------------- STARTUP / CLEANUP ----------------


def cleanup() -> None:
    shutdown_event.set()
    for led in LEDS:
        led.off()
        led.close()
    for button in BUTTONS:
        button.close()
    camera.stop()
    camera.close()


def main() -> None:
    try:
        rebuild_reference_embeddings()
        worker = threading.Thread(target=classification_loop, daemon=True)
        worker.start()

        print("System ready")
        print("Use 'add' to register an item and 'quit' to exit.")
        command_loop()
    finally:
        cleanup()
        print("Exited cleanly.")


if __name__ == "__main__":
    main()