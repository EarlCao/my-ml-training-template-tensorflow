import { useState } from "react";

const fileStructure = [
  {
    name: "📁 my_video_efficientnet_project/",
    type: "folder",
    root: true,
    desc: "🏠 Root folder — same idea as the image project, but now we handle VIDEO files (.mp4, .avi, .mov). The big difference: we first extract frames from videos, then train on those frames.",
    children: [
      {
        name: "📁 dataset/",
        type: "folder",
        desc: "🎬 All your video files live here, organized by category. The pipeline has TWO stages: raw_videos → extract frames → frames folder.",
        children: [
          {
            name: "📁 raw_videos/",
            type: "folder",
            desc: "🎥 Put your original video files here, organized into class folders. Supports .mp4, .avi, .mov, .mkv. Each video can be any length — the frame extractor will sample evenly.",
            children: [
              {
                name: "📁 fighting/",
                type: "folder",
                desc: "Example class: fighting videos. Folder name becomes the label automatically.",
                children: [
                  { name: "fight_001.mp4", type: "file", desc: "A raw video file. Can be any length — extractor will sample N frames from it." },
                  { name: "fight_002.mp4", type: "file", desc: "Another video. The more videos per class, the better!" },
                ],
              },
              {
                name: "📁 running/",
                type: "folder",
                desc: "Another action class. You can use any categories: gestures, sports, emotions, activities, etc.",
                children: [
                  { name: "run_001.mp4", type: "file", desc: "" },
                  { name: "run_002.avi", type: "file", desc: "Different video formats are fine — OpenCV handles them all." },
                ],
              },
              {
                name: "📁 sitting/",
                type: "folder",
                desc: "Add as many class folders as you need. Each folder = one category.",
              },
            ],
          },
          {
            name: "📁 frames/   ← AUTO-CREATED by extract_frames.py",
            type: "folder",
            desc: "🖼️ After running extract_frames.py, this folder is created automatically with all extracted frames organized by split and class. You don't create this manually!",
            children: [
              {
                name: "📁 train/   (70% of videos)",
                type: "folder",
                desc: "Frames from the training videos. Each video contributes N frames (e.g., 30 frames per video).",
                children: [
                  {
                    name: "📁 fighting/",
                    type: "folder",
                    desc: "Extracted frames from fighting training videos.",
                    children: [
                      { name: "fight_001_frame_0000.jpg", type: "file", desc: "Frame #0 from video fight_001. Named with video ID + frame number so you know which video it came from." },
                      { name: "fight_001_frame_0015.jpg", type: "file", desc: "Frame #15. We skip frames to avoid near-duplicate images that slow training." },
                      { name: "fight_001_frame_0030.jpg", type: "file", desc: "Frame #30. One video might produce 10–50 frames depending on your settings." },
                    ],
                  },
                  { name: "📁 running/", type: "folder", desc: "Extracted running frames." },
                  { name: "📁 sitting/", type: "folder", desc: "Extracted sitting frames." },
                ],
              },
              {
                name: "📁 val/    (20% of videos)",
                type: "folder",
                desc: "Validation frames. IMPORTANT: We split by VIDEO, not by frame. All frames from one video stay in the same split — prevents data leakage!",
                children: [
                  { name: "📁 fighting/", type: "folder", desc: "" },
                  { name: "📁 running/", type: "folder", desc: "" },
                ],
              },
              {
                name: "📁 test/   (10% of videos)",
                type: "folder",
                desc: "Test frames. Same rule — split by video, not by frame. Never mix frames from the same video across splits.",
                children: [
                  { name: "📁 fighting/", type: "folder", desc: "" },
                  { name: "📁 running/", type: "folder", desc: "" },
                ],
              },
            ],
          },
        ],
      },
      {
        name: "📁 checkpoints/",
        type: "folder",
        desc: "💾 Same as image project — auto-saved snapshots every 5 epochs. If training crashes, just re-run train.py and it resumes from the last checkpoint.",
        children: [
          { name: "checkpoint", type: "file", desc: "Points to the latest checkpoint." },
          { name: "ckpt-5.index", type: "file", desc: "Index for checkpoint at epoch 5." },
          { name: "ckpt-5.data-00000-of-00001", type: "file", desc: "Weights saved at epoch 5." },
        ],
      },
      {
        name: "📁 saved_model/",
        type: "folder",
        desc: "🏆 Fully trained model saved after training completes. Input: a single video frame (224×224 image). Output: class probabilities.",
        children: [
          { name: "saved_model.pb", type: "file", desc: "Model architecture + trained weights." },
          { name: "📁 variables/", type: "folder", desc: "Saved weight tensors.", children: [
            { name: "variables.index", type: "file", desc: "" },
            { name: "variables.data-00000-of-00001", type: "file", desc: "" },
          ]},
        ],
      },
      {
        name: "📁 tflite_model/",
        type: "folder",
        desc: "📱 Mobile-ready model. On your phone app, you feed it one video frame at a time, collect predictions for multiple frames, then average them to get the final video-level prediction.",
        children: [
          { name: "model.tflite", type: "file", desc: "🎯 The model file for your Android/iOS app. Takes a single 224×224 frame as input." },
          { name: "labels.txt", type: "file", desc: "Class names: fighting, running, sitting... one per line. Your app reads this to interpret model output." },
        ],
      },
      {
        name: "📁 logs/",
        type: "folder",
        desc: "📊 TensorBoard training logs — view with: tensorboard --logdir=logs",
        children: [
          { name: "📁 train/", type: "folder", desc: "Training accuracy + loss per epoch.", children: [{ name: "events.out.tfevents.*", type: "file", desc: "" }] },
          { name: "📁 val/", type: "folder", desc: "Validation accuracy + loss per epoch.", children: [{ name: "events.out.tfevents.*", type: "file", desc: "" }] },
        ],
      },
      {
        name: "📁 src/",
        type: "folder",
        desc: "⚙️ All your Python scripts. Run order: extract_frames → train → evaluate → convert_tflite.",
        children: [
          {
            name: "config.py",
            type: "file",
            key: "config",
            desc: "⚙️ CONFIG — All settings in one place. Includes video-specific settings like FRAMES_PER_VIDEO (how many frames to extract per video) and FRAME_SKIP (how many frames to skip between samples).",
            code: `# config.py — All your project settings

# === PATHS ===
RAW_VIDEO_DIR   = "dataset/raw_videos"
FRAMES_DIR      = "dataset/frames"
CHECKPOINT_DIR  = "checkpoints/ckpt"
SAVED_MODEL_DIR = "saved_model"
TFLITE_PATH     = "tflite_model/model.tflite"
LABELS_PATH     = "tflite_model/labels.txt"
LOG_DIR         = "logs"

# === IMAGE/MODEL SETTINGS ===
IMG_SIZE        = 224        # EfficientNetB0 needs 224x224
BATCH_SIZE      = 32
EPOCHS          = 50
NUM_CLASSES     = 3          # fighting, running, sitting
LEARNING_RATE   = 0.001
FINE_TUNE_LR    = 0.0001
CHECKPOINT_FREQ = 5          # Save every 5 epochs

# === VIDEO-SPECIFIC SETTINGS ===
FRAMES_PER_VIDEO = 30        # Extract 30 evenly-spaced frames per video
FRAME_SKIP       = 5         # Skip every 5 frames (avoids near-duplicate frames)
TRAIN_SPLIT      = 0.70      # 70% of VIDEOS go to training
VAL_SPLIT        = 0.20      # 20% of VIDEOS go to validation
TEST_SPLIT       = 0.10      # 10% of VIDEOS go to test
SEED             = 42        # For reproducible random splits`,
          },
          {
            name: "extract_frames.py  ⭐ NEW",
            type: "file",
            key: "extract",
            desc: "🎬 FRAME EXTRACTOR — The most important new file! Reads every video in raw_videos/, extracts evenly-spaced frames using OpenCV, and saves them as JPEG images into the frames/ folder. Run this FIRST before training. Takes ~10–30 min for large datasets.",
            code: `# extract_frames.py — Run this FIRST!
# Command: python src/extract_frames.py
# Requires: pip install opencv-python

import cv2, os, random
from pathlib import Path
from config import *

def extract_frames_from_video(video_path, output_dir, video_id):
    """Extract evenly-spaced frames from a single video."""
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"  ⚠️  Cannot open: {video_path.name}")
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    # Evenly space N frames across the whole video
    if total_frames < FRAMES_PER_VIDEO:
        frame_indices = list(range(total_frames))
    else:
        step = total_frames // FRAMES_PER_VIDEO
        frame_indices = [i * step for i in range(FRAMES_PER_VIDEO)]

    saved = 0
    os.makedirs(output_dir, exist_ok=True)

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Resize to model input size
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

        # Save as JPEG — named with video ID so we know the source
        filename = f"{video_id}_frame_{idx:05d}.jpg"
        cv2.imwrite(str(output_dir / filename), frame)
        saved += 1

    cap.release()
    return saved


def split_videos(video_list, seed=SEED):
    """Split LIST OF VIDEOS (not frames!) into train/val/test."""
    random.seed(seed)
    random.shuffle(video_list)
    n = len(video_list)
    train_end = int(n * TRAIN_SPLIT)
    val_end   = int(n * (TRAIN_SPLIT + VAL_SPLIT))
    return (
        video_list[:train_end],
        video_list[train_end:val_end],
        video_list[val_end:]
    )


def main():
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
    raw_dir = Path(RAW_VIDEO_DIR)
    frames_dir = Path(FRAMES_DIR)

    total_frames_saved = 0

    # Loop through each class folder (fighting, running, sitting...)
    class_folders = [f for f in raw_dir.iterdir() if f.is_dir()]
    print(f"Found {len(class_folders)} classes: {[f.name for f in class_folders]}")

    for class_folder in class_folders:
        class_name = class_folder.name
        print(f"\\n📂 Processing class: {class_name}")

        # Get all video files in this class
        videos = [f for f in class_folder.iterdir()
                  if f.suffix.lower() in video_extensions]
        print(f"   Found {len(videos)} videos")

        if not videos:
            print(f"   ⚠️  No videos found in {class_name}, skipping")
            continue

        # Split VIDEOS (not frames!) into train/val/test
        train_vids, val_vids, test_vids = split_videos(videos)
        print(f"   Split: {len(train_vids)} train / {len(val_vids)} val / {len(test_vids)} test videos")

        for split_name, split_vids in [("train", train_vids), ("val", val_vids), ("test", test_vids)]:
            out_dir = frames_dir / split_name / class_name

            for video_path in split_vids:
                video_id = video_path.stem  # filename without extension
                count = extract_frames_from_video(video_path, out_dir, video_id)
                total_frames_saved += count

    print(f"\\n✅ Done! Total frames extracted: {total_frames_saved:,}")
    print(f"📁 Frames saved to: {FRAMES_DIR}")
    print("➡️  Next step: python src/train.py")


if __name__ == "__main__":
    main()`,
          },
          {
            name: "data_loader.py",
            type: "file",
            key: "data_loader",
            desc: "📦 DATA LOADER — Almost identical to the image version! After extract_frames.py runs, the frames/ folder looks exactly like an image dataset. TF reads it the same way. Added stronger augmentation for video frames.",
            code: `# data_loader.py — Load extracted frames as a dataset

import tensorflow as tf
from config import *

def get_datasets():
    # Stronger augmentation helps with video variety
    # (lighting changes, camera angles, motion blur)
    def augment(image, label):
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, 0.2)
        image = tf.image.random_contrast(image, 0.8, 1.2)
        image = tf.image.random_saturation(image, 0.8, 1.2)
        return image, label

    def preprocess(image, label):
        # Normalize from 0-255 to 0.0-1.0
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    # Load frames just like images — TF doesn't know they came from videos!
    train_ds = tf.keras.utils.image_dataset_from_directory(
        f"{FRAMES_DIR}/train",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
        seed=42
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        f"{FRAMES_DIR}/val",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical"
    )

    class_names = train_ds.class_names

    # Apply augmentation only to training data
    train_ds = (train_ds
        .map(preprocess)
        .map(augment)
        .cache()
        .shuffle(buffer_size=2000)
        .prefetch(tf.data.AUTOTUNE))

    val_ds = (val_ds
        .map(preprocess)
        .cache()
        .prefetch(tf.data.AUTOTUNE))

    return train_ds, val_ds, class_names`,
          },
          {
            name: "model.py",
            type: "file",
            key: "model",
            desc: "🧠 MODEL — Same EfficientNetB0 with transfer learning. The model takes ONE frame as input and outputs class probabilities. At inference time, we feed multiple frames and average the results.",
            code: `# model.py — Same EfficientNet model as image project

import tensorflow as tf
from config import *

def build_model():
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",        # Pre-trained on 1M images
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base_model.trainable = False   # Freeze pre-trained layers

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)  # Helps with video variety
    x = tf.keras.layers.Dropout(0.4)(x)           # Higher dropout for video
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base_model

def unfreeze_model(model, base_model):
    """Phase 2: Unfreeze top EfficientNet layers for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model`,
          },
          {
            name: "train.py",
            type: "file",
            key: "train",
            desc: "🚀 TRAINING SCRIPT — Same as image project. Has full checkpoint resume support. If stopped, run again and it continues from last checkpoint. Includes two-phase training: first train head, then fine-tune EfficientNet layers.",
            code: `# train.py — Run AFTER extract_frames.py
# Command: python src/train.py

import os, tensorflow as tf
from config import *
from data_loader import get_datasets
from model import build_model, unfreeze_model

# ── 1. Load frame data ────────────────────────────────────
train_ds, val_ds, class_names = get_datasets()
print(f"✅ Classes: {class_names}")
print(f"✅ Loaded frames from: {FRAMES_DIR}")

# Save labels for mobile app
os.makedirs("tflite_model", exist_ok=True)
with open(LABELS_PATH, "w") as f:
    f.write("\\n".join(class_names))

# ── 2. Build model ────────────────────────────────────────
model, base_model = build_model()

# ── 3. Checkpoint setup — resume if interrupted ───────────
checkpoint = tf.train.Checkpoint(model=model)
manager   = tf.train.CheckpointManager(checkpoint, CHECKPOINT_DIR, max_to_keep=5)

start_epoch = 0
if manager.latest_checkpoint:
    checkpoint.restore(manager.latest_checkpoint)
    ckpt_num    = manager.latest_checkpoint.split("-")[-1]
    start_epoch = int(ckpt_num) * CHECKPOINT_FREQ
    print(f"🔁 Resumed from checkpoint — epoch {start_epoch}")
else:
    print("🆕 Starting fresh training")

# ── 4. Callbacks ──────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.TensorBoard(log_dir=LOG_DIR, histogram_freq=1),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=10, restore_best_weights=True),
    tf.keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs:
            manager.save() if (epoch+1) % CHECKPOINT_FREQ == 0 else None
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, verbose=1)  # Lower LR if stuck
]

# ── 5. Phase 1: Train only top layers ─────────────────────
print("\\n🏋️  Phase 1: Training classifier head (EfficientNet frozen)...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    initial_epoch=start_epoch,
    callbacks=callbacks
)

# ── 6. Phase 2: Fine-tune ─────────────────────────────────
print("\\n🔧 Phase 2: Fine-tuning EfficientNet layers...")
model = unfreeze_model(model, base_model)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS + 20,
    initial_epoch=EPOCHS,
    callbacks=callbacks
)

# ── 7. Save ───────────────────────────────────────────────
model.save(SAVED_MODEL_DIR)
print(f"\\n✅ Model saved → {SAVED_MODEL_DIR}")
print("➡️  Next: python src/video_predict.py  OR  python src/convert_tflite.py")`,
          },
          {
            name: "video_predict.py  ⭐ NEW",
            type: "file",
            key: "video_predict",
            desc: "🎥 VIDEO PREDICTOR — New script for video inference! Loads a video, extracts frames, runs the model on each frame, then AVERAGES all predictions to get the final answer. This is how you test the model on a real video before deploying to mobile.",
            code: `# video_predict.py — Test your model on a real video
# Command: python src/video_predict.py --video path/to/video.mp4

import cv2, numpy as np, tensorflow as tf, argparse
from pathlib import Path
from config import *

def predict_video(video_path, model, class_names, num_frames=FRAMES_PER_VIDEO):
    """
    Predict a video's class by:
    1. Extracting N evenly-spaced frames
    2. Running model on EACH frame
    3. AVERAGING all predictions → final answer
    This is called 'late fusion' or 'frame averaging'.
    """
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    duration     = total_frames / fps

    print(f"📹 Video: {Path(video_path).name}")
    print(f"   Duration: {duration:.1f}s | FPS: {fps:.0f} | Frames: {total_frames}")

    # Evenly sample frames
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    all_preds = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue

        # Preprocess frame exactly like training
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (IMG_SIZE, IMG_SIZE))
        frame_norm = frame_resized.astype(np.float32) / 255.0
        frame_batch = np.expand_dims(frame_norm, axis=0)  # Add batch dim

        # Get prediction for this single frame
        pred = model.predict(frame_batch, verbose=0)[0]
        all_preds.append(pred)

    cap.release()

    # Average predictions across all frames
    avg_pred   = np.mean(all_preds, axis=0)
    class_idx  = np.argmax(avg_pred)
    confidence = avg_pred[class_idx] * 100

    print(f"\\n🎯 Prediction: {class_names[class_idx].upper()}")
    print(f"   Confidence: {confidence:.1f}%")
    print("\\n   All class scores:")
    for name, score in zip(class_names, avg_pred):
        bar = "█" * int(score * 20)
        print(f"   {name:15s}: {score*100:5.1f}%  {bar}")

    return class_names[class_idx], confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to video file")
    args = parser.parse_args()

    model = tf.keras.models.load_model(SAVED_MODEL_DIR)
    with open(LABELS_PATH) as f:
        class_names = [line.strip() for line in f.readlines()]

    predict_video(args.video, model, class_names)`,
          },
          {
            name: "evaluate.py",
            type: "file",
            key: "evaluate",
            desc: "📊 EVALUATE — Tests performance on the test set at VIDEO level (not frame level). Groups test frames back into their source videos, averages predictions, then reports true video-level accuracy.",
            code: `# evaluate.py — Measure video-level accuracy on test set
# Command: python src/evaluate.py

import os, numpy as np, tensorflow as tf
from collections import defaultdict
from config import *

model = tf.keras.models.load_model(SAVED_MODEL_DIR)
with open(LABELS_PATH) as f:
    class_names = [l.strip() for l in f.readlines()]

test_dir  = f"{FRAMES_DIR}/test"
correct, total = 0, 0

print("🧪 Evaluating at VIDEO level...\\n")

for class_idx, class_name in enumerate(class_names):
    class_dir = os.path.join(test_dir, class_name)
    if not os.path.exists(class_dir):
        continue

    # Group frames by their source video
    video_frames = defaultdict(list)
    for fname in os.listdir(class_dir):
        if not fname.lower().endswith(".jpg"):
            continue
        # Filename format: videoID_frame_NNNNN.jpg
        video_id = "_".join(fname.split("_")[:-2])
        video_frames[video_id].append(os.path.join(class_dir, fname))

    # Predict each video by averaging its frames
    for video_id, frame_paths in video_frames.items():
        preds = []
        for fp in frame_paths:
            img = tf.keras.utils.load_img(fp, target_size=(IMG_SIZE, IMG_SIZE))
            arr = tf.keras.utils.img_to_array(img) / 255.0
            arr = np.expand_dims(arr, 0)
            preds.append(model.predict(arr, verbose=0)[0])

        avg_pred   = np.mean(preds, axis=0)
        predicted  = np.argmax(avg_pred)

        if predicted == class_idx:
            correct += 1
        total += 1

    print(f"  {class_name}: processed {len(video_frames)} videos")

print(f"\\n✅ Video-Level Accuracy: {correct}/{total} = {correct/total*100:.1f}%")`,
          },
          {
            name: "convert_tflite.py",
            type: "file",
            key: "convert",
            desc: "📱 CONVERTER — Converts the trained model to TFLite with INT8 quantization. Input/output is identical to the image version. Your mobile app will call it one frame at a time and average results.",
            code: `# convert_tflite.py — Convert to mobile TFLite model
# Command: python src/convert_tflite.py

import tensorflow as tf, numpy as np, os
from config import *

print("📦 Loading saved model...")
converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)

# INT8 quantization — 4x smaller, runs fast on mobile CPUs
converter.optimizations = [tf.lite.Optimize.DEFAULT]

def representative_data_gen():
    """Feed ~100 frames for calibration during quantization."""
    val_dir = f"{FRAMES_DIR}/val"
    count = 0
    for class_name in os.listdir(val_dir):
        class_dir = os.path.join(val_dir, class_name)
        for fname in os.listdir(class_dir)[:35]:  # ~35 frames per class
            path = os.path.join(class_dir, fname)
            img = tf.keras.utils.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
            arr = tf.keras.utils.img_to_array(img) / 255.0
            yield [np.expand_dims(arr, 0).astype(np.float32)]
            count += 1
            if count >= 100:
                return

converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.uint8
converter.inference_output_type = tf.uint8

tflite_model = converter.convert()

os.makedirs("tflite_model", exist_ok=True)
with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

size_mb = len(tflite_model) / 1_000_000
print(f"\\n✅ TFLite model: {TFLITE_PATH} ({size_mb:.2f} MB)")
print(f"🏷️  Labels file:  {LABELS_PATH}")
print("\\n📱 On your phone app:")
print("   → Extract frames from camera video")
print("   → Run model on each frame")
print("   → Average all frame predictions")
print("   → Show the winning class!")`,
          },
        ],
      },
      {
        name: "requirements.txt",
        type: "file",
        key: "requirements",
        desc: "📋 Dependencies. opencv-python is new here — needed for reading video files and extracting frames.",
        code: `tensorflow>=2.13.0
opencv-python>=4.8.0    # NEW — for reading video files
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
Pillow>=10.0.0`,
      },
      {
        name: "README.md",
        type: "file",
        key: "readme",
        desc: "📖 Instructions for the project — setup, run order, and mobile integration notes.",
        code: `# Video EfficientNet TFLite Project

## Setup
pip install -r requirements.txt

## Step 1 — Organize raw videos
dataset/raw_videos/
  class1/  video1.mp4  video2.mp4 ...
  class2/  video3.mp4  video4.mp4 ...

## Step 2 — Extract frames (run FIRST)
python src/extract_frames.py
# Creates dataset/frames/ automatically

## Step 3 — Train model (resumes if interrupted)
python src/train.py
# View live charts: tensorboard --logdir=logs

## Step 4 — Test on a video
python src/video_predict.py --video my_test_video.mp4

## Step 5 — Evaluate test set
python src/evaluate.py

## Step 6 — Convert for mobile
python src/convert_tflite.py

## Mobile output
tflite_model/model.tflite  ← Add to Android/iOS app
tflite_model/labels.txt    ← Class names`,
      },
    ],
  },
];

const FILE_COLORS = {
  folder: "#3B82F6",
  file: "#6B7280",
  config: "#F59E0B",
  extract: "#EC4899",
  data_loader: "#10B981",
  model: "#8B5CF6",
  train: "#EF4444",
  video_predict: "#F97316",
  convert: "#06B6D4",
  evaluate: "#14B8A6",
  requirements: "#84CC16",
  readme: "#A78BFA",
};

const PHASE_STEPS = [
  { icon: "🎥", label: "Organize Videos", desc: "Put .mp4/.avi files in raw_videos/class_name/ folders", color: "#3B82F6" },
  { icon: "📦", label: "Install Deps", desc: "pip install -r requirements.txt  (includes opencv-python)", color: "#8B5CF6" },
  { icon: "⚙️", label: "Configure", desc: "Edit config.py — set NUM_CLASSES, FRAMES_PER_VIDEO, etc.", color: "#F59E0B" },
  { icon: "🖼️", label: "Extract Frames", desc: "python src/extract_frames.py — creates dataset/frames/ (~10–30 min)", color: "#EC4899" },
  { icon: "🚀", label: "Train Model", desc: "python src/train.py — checkpoints auto-saved every 5 epochs", color: "#EF4444" },
  { icon: "🎬", label: "Test on Video", desc: "python src/video_predict.py --video test.mp4", color: "#F97316" },
  { icon: "📊", label: "Evaluate", desc: "python src/evaluate.py — video-level accuracy on test set", color: "#14B8A6" },
  { icon: "📱", label: "Convert + Deploy", desc: "python src/convert_tflite.py → add model.tflite to mobile app", color: "#06B6D4" },
];

const VS_ROWS = [
  { aspect: "Raw input", image: "JPEG / PNG files", video: ".mp4 / .avi / .mov files" },
  { aspect: "First step", image: "Load images directly", video: "Extract frames (extract_frames.py)" },
  { aspect: "New dependency", image: "—", video: "opencv-python" },
  { aspect: "Dataset split rule", image: "Split by image", video: "Split by VIDEO (prevent leakage!)" },
  { aspect: "Model input", image: "1 image → prediction", video: "1 frame → prediction" },
  { aspect: "Inference", image: "Predict single image", video: "Predict many frames, then average" },
  { aspect: "Model architecture", image: "EfficientNetB0", video: "EfficientNetB0 (same!)" },
  { aspect: "Checkpoints", image: "Every 5 epochs", video: "Every 5 epochs (same!)" },
  { aspect: "TFLite output", image: "model.tflite", video: "model.tflite (same format!)" },
];

function FileNode({ node, depth = 0 }) {
  const [open, setOpen] = useState(depth < 2);
  const [selected, setSelected] = useState(false);
  const color = FILE_COLORS[node.key] || FILE_COLORS[node.type];
  const hasChildren = node.children && node.children.length > 0;
  const hasCode = !!node.code;

  return (
    <div style={{ marginLeft: depth === 0 ? 0 : 16 }}>
      <div
        onClick={() => {
          if (hasChildren) setOpen(!open);
          if (hasCode || node.desc) setSelected(!selected);
        }}
        style={{
          display: "flex", alignItems: "flex-start", gap: 6,
          padding: "5px 8px", borderRadius: 6, cursor: "pointer",
          background: selected ? "#1E293B" : "transparent",
          marginBottom: 2, transition: "background 0.15s",
        }}
        onMouseEnter={e => { if (!selected) e.currentTarget.style.background = "#0F172A"; }}
        onMouseLeave={e => { if (!selected) e.currentTarget.style.background = "transparent"; }}
      >
        <span style={{ fontSize: 13, marginTop: 1, flexShrink: 0 }}>
          {hasChildren ? (open ? "▾" : "▸") : "·"}
        </span>
        <span style={{ fontSize: 13, color, fontFamily: "monospace", fontWeight: node.root ? 700 : 400 }}>
          {node.name}
        </span>
      </div>

      {selected && node.desc && (
        <div style={{
          margin: "4px 0 6px 24px", padding: "10px 14px",
          background: "#0F172A", borderLeft: `3px solid ${color}`,
          borderRadius: "0 8px 8px 0",
        }}>
          <p style={{ color: "#CBD5E1", fontSize: 13, margin: 0, lineHeight: 1.6 }}>{node.desc}</p>
          {hasCode && (
            <pre style={{
              marginTop: 10, padding: "10px 12px", background: "#020617",
              borderRadius: 6, fontSize: 11.5, color: "#A5F3FC",
              overflowX: "auto", lineHeight: 1.6, maxHeight: 300, overflowY: "auto",
            }}>
              <code>{node.code}</code>
            </pre>
          )}
        </div>
      )}

      {hasChildren && open && (
        <div>
          {node.children.map((child, i) => <FileNode key={i} node={child} depth={depth + 1} />)}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("structure");

  return (
    <div style={{ minHeight: "100vh", background: "#0B1120", color: "#E2E8F0", fontFamily: "'Inter', system-ui, sans-serif", padding: "24px 16px" }}>
      <div style={{ maxWidth: 860, margin: "0 auto" }}>

        <div style={{ marginBottom: 28, textAlign: "center" }}>
          <div style={{ fontSize: 36, marginBottom: 8 }}>🎬⚡📱</div>
          <h1 style={{ margin: 0, fontSize: 24, fontWeight: 700, color: "#F1F5F9" }}>
            Video + EfficientNet → TFLite
          </h1>
          <p style={{ margin: "8px 0 0", color: "#94A3B8", fontSize: 14 }}>
            Train a video classification model and deploy to mobile
          </p>
        </div>

        <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
          {[
            { id: "structure", label: "📂 File Structure" },
            { id: "workflow", label: "🗺️ Workflow" },
            { id: "compare", label: "🔄 vs Image Project" },
            { id: "tips", label: "💡 Video Tips" },
          ].map(tab => (
            <button key={tab.id} onClick={() => setActiveTab(tab.id)} style={{
              padding: "8px 14px", borderRadius: 8, border: "none", cursor: "pointer",
              fontSize: 13, fontWeight: 600,
              background: activeTab === tab.id ? "#3B82F6" : "#1E293B",
              color: activeTab === tab.id ? "white" : "#94A3B8",
              transition: "all 0.15s",
            }}>
              {tab.label}
            </button>
          ))}
        </div>

        {activeTab === "structure" && (
          <div>
            <div style={{ background: "#0F172A", border: "1px solid #1E293B", borderRadius: 10, padding: "8px 10px", marginBottom: 12 }}>
              <div style={{ display: "flex", gap: 20, padding: "8px 6px", flexWrap: "wrap" }}>
                {[
                  { color: "#EC4899", label: "⭐ New in video project" },
                  { color: "#EF4444", label: "🚀 Training script" },
                  { color: "#F97316", label: "🎬 Video inference" },
                ].map(l => (
                  <div key={l.label} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <div style={{ width: 10, height: 10, borderRadius: 2, background: l.color }} />
                    <span style={{ fontSize: 12, color: "#64748B" }}>{l.label}</span>
                  </div>
                ))}
              </div>
            </div>
            <div style={{ background: "#111827", border: "1px solid #1E293B", borderRadius: 12, padding: "16px 12px", marginBottom: 16 }}>
              <p style={{ color: "#64748B", fontSize: 12, margin: "0 0 12px 0", padding: "0 8px" }}>
                👆 Click any file or folder to see what it does and view its code
              </p>
              {fileStructure.map((node, i) => <FileNode key={i} node={node} depth={0} />)}
            </div>
          </div>
        )}

        {activeTab === "workflow" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ background: "#1C0A2E", border: "1px solid #5B21B6", borderRadius: 10, padding: "12px 16px", marginBottom: 4 }}>
              <div style={{ color: "#C4B5FD", fontWeight: 700, fontSize: 13, marginBottom: 4 }}>⭐ Key Difference from Image Project</div>
              <p style={{ color: "#A78BFA", fontSize: 13, margin: 0, lineHeight: 1.6 }}>
                You have one EXTRA step: <strong>extract_frames.py</strong>. Run this first to convert your videos into individual JPEG frames. After that, training works exactly like an image project!
              </p>
            </div>
            {PHASE_STEPS.map((step, i) => (
              <div key={i} style={{
                display: "flex", alignItems: "flex-start", gap: 14,
                background: "#111827", border: "1px solid #1E293B",
                borderRadius: 10, padding: "14px 16px",
                borderLeft: i === 3 ? `3px solid #EC4899` : "1px solid #1E293B",
              }}>
                <div style={{
                  fontSize: 20, flexShrink: 0, width: 40, height: 40,
                  display: "flex", alignItems: "center", justifyContent: "center",
                  background: `${step.color}22`, borderRadius: 8, border: `1px solid ${step.color}44`,
                }}>
                  {step.icon}
                </div>
                <div>
                  <div style={{ fontWeight: 700, color: step.color, fontSize: 14 }}>
                    {step.label} {i === 3 ? "⭐ NEW" : ""}
                  </div>
                  <div style={{ color: "#94A3B8", fontSize: 13, marginTop: 3, fontFamily: step.desc.includes("python") ? "monospace" : "inherit" }}>
                    {step.desc}
                  </div>
                </div>
              </div>
            ))}

            <div style={{ background: "#0F2A1A", border: "1px solid #166534", borderRadius: 10, padding: "14px 16px", marginTop: 4 }}>
              <div style={{ color: "#4ADE80", fontWeight: 700, fontSize: 14, marginBottom: 6 }}>🎬 Frame Averaging — How Video Prediction Works</div>
              <div style={{ display: "flex", gap: 8, alignItems: "center", color: "#86EFAC", fontSize: 13, flexWrap: "wrap" }}>
                <span style={{ background: "#14532D", padding: "4px 10px", borderRadius: 6 }}>Video</span>
                <span>→</span>
                <span style={{ background: "#14532D", padding: "4px 10px", borderRadius: 6 }}>30 Frames</span>
                <span>→</span>
                <span style={{ background: "#14532D", padding: "4px 10px", borderRadius: 6 }}>30 Predictions</span>
                <span>→</span>
                <span style={{ background: "#166534", padding: "4px 10px", borderRadius: 6, fontWeight: 700 }}>Average → Final Class</span>
              </div>
              <p style={{ color: "#86EFAC", fontSize: 13, marginTop: 10, marginBottom: 0, lineHeight: 1.6 }}>
                The model sees one frame at a time. We collect all its predictions, then pick the class with the highest average score. Simple and effective!
              </p>
            </div>
          </div>
        )}

        {activeTab === "compare" && (
          <div>
            <div style={{ background: "#111827", border: "1px solid #1E293B", borderRadius: 12, overflow: "hidden" }}>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", background: "#1E293B" }}>
                <div style={{ padding: "10px 14px", fontWeight: 700, fontSize: 13, color: "#94A3B8" }}>Aspect</div>
                <div style={{ padding: "10px 14px", fontWeight: 700, fontSize: 13, color: "#3B82F6" }}>🖼️ Image Project</div>
                <div style={{ padding: "10px 14px", fontWeight: 700, fontSize: 13, color: "#EC4899" }}>🎬 Video Project</div>
              </div>
              {VS_ROWS.map((row, i) => (
                <div key={i} style={{
                  display: "grid", gridTemplateColumns: "1fr 1fr 1fr",
                  borderTop: "1px solid #1E293B",
                  background: i % 2 === 0 ? "#111827" : "#0F172A"
                }}>
                  <div style={{ padding: "10px 14px", fontSize: 13, color: "#64748B", fontWeight: 600 }}>{row.aspect}</div>
                  <div style={{ padding: "10px 14px", fontSize: 12, color: "#94A3B8", fontFamily: "monospace" }}>{row.image}</div>
                  <div style={{ padding: "10px 14px", fontSize: 12, color: row.video !== row.image ? "#F9A8D4" : "#94A3B8", fontFamily: "monospace", fontWeight: row.video !== row.image ? 600 : 400 }}>{row.video}</div>
                </div>
              ))}
            </div>
            <div style={{ background: "#111827", border: "1px solid #1E293B", borderRadius: 10, padding: "14px 16px", marginTop: 12 }}>
              <div style={{ color: "#F1F5F9", fontWeight: 700, fontSize: 14, marginBottom: 8 }}>📁 New Files in Video Project</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {[
                  { file: "extract_frames.py", color: "#EC4899", reason: "Reads .mp4/.avi files and saves frames as JPEGs using OpenCV" },
                  { file: "video_predict.py", color: "#F97316", reason: "Runs inference on a real video by averaging frame predictions" },
                ].map(item => (
                  <div key={item.file} style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
                    <span style={{ fontFamily: "monospace", fontSize: 13, color: item.color, flexShrink: 0 }}>{item.file}</span>
                    <span style={{ color: "#94A3B8", fontSize: 13 }}>— {item.reason}</span>
                  </div>
                ))}
              </div>
              <div style={{ marginTop: 10, padding: "8px 12px", background: "#0F172A", borderRadius: 8 }}>
                <span style={{ color: "#64748B", fontSize: 12 }}>Everything else (model.py, train.py, convert_tflite.py, config.py) works the same ✅</span>
              </div>
            </div>
          </div>
        )}

        {activeTab === "tips" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {[
              { icon: "⚠️", title: "Split by VIDEO, not by Frame!", color: "#EF4444",
                tip: "This is the #1 beginner mistake with video datasets. If video_001 has 30 frames and you put 20 in train and 10 in test — the model 'cheats' because test frames look almost identical to train frames. Always keep ALL frames from one video in the SAME split." },
              { icon: "🖼️", title: "How many frames to extract?",
                tip: "30 frames per video is a good starting point. Too few = model misses action. Too many = near-duplicate frames that slow training. For fast actions (punch, kick), use more frames (50+). For slow actions (sitting, walking), 10–20 is enough." },
              { icon: "⏱️", title: "Frame extraction time",
                tip: "expect extract_frames.py to take 10–60 minutes for large datasets. Run it overnight if needed. It only needs to be run ONCE — the output frames stay on disk and you can re-train as many times as you want." },
              { icon: "💾", title: "Storage warning",
                tip: "Videos compressed with H.264 are small, but extracted JPEG frames take much more space. 150k frames at 224×224 JPEG ≈ 3–8 GB. Make sure you have enough disk space before running extraction." },
              { icon: "📱", title: "Mobile integration (Android)",
                tip: "On Android, use CameraX to capture video frames. Feed each frame to your TFLite model via ImageProcessor. Collect 15–30 predictions over 1–2 seconds, then show the average result. TensorFlow Lite Task Library has a VideoClassifier helper class." },
              { icon: "🍎", title: "Mobile integration (iOS)",
                tip: "Use AVCaptureSession to grab video frames. Pass each CVPixelBuffer through your TFLite interpreter. Average predictions over time. Apple's Vision framework also works well alongside TFLite." },
              { icon: "🚀", title: "Want better accuracy?",
                tip: "Try EfficientNetB3 or B4 for better accuracy (at the cost of speed). For true video understanding (temporal motion), look into MoViNet or VideoSwin Transformer — but those are more advanced. For most action recognition tasks, frame averaging with EfficientNet gets 85–95% accuracy." },
            ].map((tip, i) => (
              <div key={i} style={{ background: "#111827", border: `1px solid ${tip.color ? "#3F1010" : "#1E293B"}`, borderRadius: 10, padding: "14px 16px" }}>
                <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
                  <span style={{ fontSize: 20, flexShrink: 0 }}>{tip.icon}</span>
                  <div>
                    <div style={{ fontWeight: 700, color: tip.color || "#F1F5F9", fontSize: 14, marginBottom: 5 }}>{tip.title}</div>
                    <div style={{ color: "#94A3B8", fontSize: 13, lineHeight: 1.65 }}>{tip.tip}</div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}

      </div>
    </div>
  );
}
