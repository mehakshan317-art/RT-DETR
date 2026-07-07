# --- 0. Import ---
import os
import glob
import subprocess
import sys
from ultralytics import RTDETR

# --- 1. Model path (using your existing Model folder) ---
model_path = 'Model/best (2).pt'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Model not found at '{model_path}'. Please check the path.")

print("✅ Loading model...")
model = RTDETR(model_path)

# --- 2. Find the video inside the 'Video' folder ---
video_folder = 'Video'
# Look for any file starting with 'test 1' (e.g., test 1.mp4, test 1.avi)
search_pattern = os.path.join(video_folder, 'test 1.*')
videos = glob.glob(search_pattern)

# If not found, fallback to any video file in the Video folder
if not videos:
    videos = glob.glob(os.path.join(video_folder, '*.mp4')) + \
             glob.glob(os.path.join(video_folder, '*.avi')) + \
             glob.glob(os.path.join(video_folder, '*.mkv'))

if not videos:
    raise FileNotFoundError(f"❌ No video found in the '{video_folder}' folder. Please place 'test 1' there with a valid extension.")

video_path = videos[0]
print(f"✅ Found video: {video_path}")

# --- 3. Run inference with stream=True ---
print("🚀 Running inference (imgsz=320, stream=True)...")
results = model.predict(
    source=video_path,
    imgsz=640,          
    conf=0.25,          
    iou=0.5,
    max_det=100,
    stream=True,        # Processes frame-by-frame to save local RAM/VRAM
    save=True,          # Saves the output automatically to runs/detect/predict/
    show=False          # Set to True if you want a live preview pop-up while processing
)

# Iterate through the generator to force execution
for _ in results:
    pass

print(f"\n✅ Video processing completed successfully!")

# --- 4. Locate and open the output folder/video ---
output_dirs = glob.glob("runs/detect/predict*")
if output_dirs:
    latest_dir = max(output_dirs, key=os.path.getmtime)
    print(f"📂 Output saved to: {os.path.abspath(latest_dir)}")
    
    # Optional: Automatically open the output folder in File Explorer / Finder
    try:
        if sys.platform == "win32":
            os.startfile(latest_dir)
        elif sys.platform == "darwin": # macOS
            subprocess.Popen(["open", latest_dir])
        else: # Linux
            subprocess.Popen(["xdg-open", latest_dir])
    except Exception:
        pass