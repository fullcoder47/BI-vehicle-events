DEFAULT_SOURCE = "https://www.youtube.com/watch?v=_nvG0c9keWI"
REPORT_PATH = "reports/vehicle_events.csv"

# Final live defaults: stable boxes, invisible middle virtual line, count boxed unique vehicles
OUTPUT_WIDTH = 900
YOLO_IMAGE_SIZE = 384
FRAME_SKIP = 2
CONFIDENCE_LIMIT = 0.35

# Line is kept logically in the middle, but not drawn and not used for counting by default.
LINE_Y_RATIO = 0.50
SHOW_VIRTUAL_LINE = False
COUNT_MODE = "unique_boxed"  # unique_boxed = count each boxed tracked vehicle once

JPEG_QUALITY = 84
MAX_TRAJECTORY = 50
DRAW_STALE_FRAMES = 18
VEHICLE_CLASSES = ["car", "motorcycle", "bus", "truck"]
