import { useState } from "react";

const fileStructure = [
  {
    name: "📁 my_efficientnet_project/",
    type: "folder",
    root: true,
    desc: "🏠 Root folder — this is your entire project. Everything lives here.",
    children: [
      {
        name: "📁 dataset/",
        type: "folder",
        desc: "🖼️ All your 150,000 images go here, organized by category (class). TensorFlow will automatically read folder names as labels.",
        children: [
          {
            name: "📁 train/   (105,000 images — 70%)",
            type: "folder",
            desc: "🎓 Training data. The model LEARNS from these images. Use 70% of your total data here.",
            children: [
              { name: "📁 cats/", type: "folder", desc: "Put all cat images here. TF reads the folder name 'cats' as the label automatically." },
              { name: "📁 dogs/", type: "folder", desc: "Put all dog images here. Same concept — folder name = label." },
              { name: "📁 birds/", type: "folder", desc: "Add as many class folders as you need. Each folder = one category." },
            ],
          },
          {
            name: "📁 val/     (30,000 images — 20%)",
            type: "folder",
            desc: "🔍 Validation data. The model CHECKS how well it's doing during training — but never learns from these. Helps you catch overfitting.",
            children: [
              { name: "📁 cats/", type: "folder", desc: "Same classes as train, different images." },
              { name: "📁 dogs/", type: "folder", desc: "The model uses these to validate accuracy after each epoch." },
              { name: "📁 birds/", type: "folder", desc: "" },
            ],
          },
          {
            name: "📁 test/    (15,000 images — 10%)",
            type: "folder",
            desc: "🧪 Test data. Used ONLY after training is 100% done. Think of it as the final exam — never peek during training.",
            children: [
              { name: "📁 cats/", type: "folder", desc: "Images the model has never seen at all." },
              { name: "📁 dogs/", type: "folder", desc: "Final performance measurement happens here." },
              { name: "📁 birds/", type: "folder", desc: "" },
            ],
          },
        ],
      },
      {
        name: "📁 checkpoints/",
        type: "folder",
        desc: "💾 Auto-saved snapshots of your model during training. If your computer crashes or power cuts out, you can RESUME from the last checkpoint instead of starting over!",
        children: [
          { name: "checkpoint", type: "file", desc: "A text file TF creates that says which checkpoint is the latest." },
          { name: "ckpt-5.index", type: "file", desc: "Index file for checkpoint #5. TF uses this to find the saved weights." },
          { name: "ckpt-5.data-00000-of-00001", type: "file", desc: "The actual saved weights data for checkpoint #5. This is the big file." },
          { name: "ckpt-10.index", type: "file", desc: "Checkpoint saved at epoch 10 — TF auto-names these." },
          { name: "ckpt-10.data-00000-of-00001", type: "file", desc: "Weights at epoch 10. Each checkpoint = a save point you can reload." },
        ],
      },
      {
        name: "📁 saved_model/",
        type: "folder",
        desc: "🏆 Your fully trained model saved in TensorFlow's standard format. This is what you export BEFORE converting to TFLite.",
        children: [
          { name: "saved_model.pb", type: "file", desc: "The model architecture + weights in one file (.pb = Protocol Buffer format). This is TF's native save format." },
          {
            name: "📁 variables/",
            type: "folder",
            desc: "Stores the model's learned weights separately.",
            children: [
              { name: "variables.index", type: "file", desc: "Lookup table for the variables." },
              { name: "variables.data-00000-of-00001", type: "file", desc: "The actual trained weight values." },
            ],
          },
        ],
      },
      {
        name: "📁 tflite_model/",
        type: "folder",
        desc: "📱 The final mobile-ready model. TFLite models are compressed and optimized to run on Android/iOS with low memory and battery usage.",
        children: [
          { name: "model.tflite", type: "file", desc: "🎯 THE file you put into your mobile app! Tiny, fast, and optimized. Usually 5–20x smaller than the original model." },
          { name: "labels.txt", type: "file", desc: "A simple text file listing your class names (cats, dogs, birds...). Your mobile app reads this to know what label matches which output number." },
        ],
      },
      {
        name: "📁 logs/",
        type: "folder",
        desc: "📊 Training logs for TensorBoard — a visual dashboard where you can watch accuracy and loss curves in real-time as your model trains.",
        children: [
          {
            name: "📁 train/",
            type: "folder",
            desc: "Training metrics logged here (loss, accuracy per step).",
            children: [{ name: "events.out.tfevents.*", type: "file", desc: "TensorBoard event file. Run: tensorboard --logdir=logs to view graphs." }],
          },
          {
            name: "📁 val/",
            type: "folder",
            desc: "Validation metrics logged here so you can compare train vs val curves.",
            children: [{ name: "events.out.tfevents.*", type: "file", desc: "Validation accuracy and loss over time." }],
          },
        ],
      },
      {
        name: "📁 src/",
        type: "folder",
        desc: "⚙️ Source code folder. All your Python scripts live here. This is where the magic happens.",
        children: [
          {
            name: "config.py",
            type: "file",
            key: "config",
            desc: "⚙️ CONFIG FILE — All your settings in one place. Change image size, batch size, learning rate, number of epochs HERE. Never hardcode numbers in other files!",
            code: `# config.py — Your project settings

# === PATHS ===
TRAIN_DIR   = "dataset/train"
VAL_DIR     = "dataset/val"
TEST_DIR    = "dataset/test"
CHECKPOINT_DIR = "checkpoints/ckpt"
SAVED_MODEL_DIR = "saved_model"
TFLITE_PATH = "tflite_model/model.tflite"
LABELS_PATH = "tflite_model/labels.txt"
LOG_DIR     = "logs"

# === MODEL SETTINGS ===
IMG_SIZE    = 224        # EfficientNetB0 needs 224x224 pixels
BATCH_SIZE  = 32         # How many images to process at once
EPOCHS      = 50         # Max number of training rounds
NUM_CLASSES = 3          # How many categories (cats, dogs, birds = 3)

# === TRAINING SETTINGS ===
LEARNING_RATE  = 0.001   # How fast the model learns
FINE_TUNE_LR   = 0.0001  # Slower rate for fine-tuning
CHECKPOINT_FREQ = 5       # Save checkpoint every 5 epochs`,
          },
          {
            name: "data_loader.py",
            type: "file",
            key: "data_loader",
            desc: "📦 DATA LOADER — Reads your 150k images from disk, resizes them to 224×224, applies data augmentation (flips, rotations) to make the model more robust, and creates efficient batches.",
            code: `# data_loader.py — Load and prepare your images

import tensorflow as tf
from config import *

def get_datasets():
    # Augmentation = randomly flip/rotate images to help model generalize
    train_aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    def preprocess(image, label):
        # Normalize pixels from 0-255 to 0-1 range
        image = tf.cast(image, tf.float32) / 255.0
        return image, label

    # Load from folder structure automatically
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical"   # One-hot encoding
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical"
    )

    # Save class names for labels.txt
    class_names = train_ds.class_names

    # Apply preprocessing + cache in memory for speed
    train_ds = train_ds.map(preprocess).cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
    val_ds   = val_ds.map(preprocess).cache().prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, class_names`,
          },
          {
            name: "model.py",
            type: "file",
            key: "model",
            desc: "🧠 MODEL FILE — Builds your EfficientNet model. Uses Transfer Learning: takes EfficientNetB0 pre-trained on 1M images (ImageNet), freezes those layers, then adds YOUR custom classification head on top.",
            code: `# model.py — Build the EfficientNet model

import tensorflow as tf
from config import *

def build_model():
    # Load EfficientNetB0 — already trained on 1 million images!
    # include_top=False means we remove its original classifier
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",        # Use pre-trained weights
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # FREEZE base model — don't change its learned weights yet
    base_model.trainable = False

    # Build full model
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)  # Flatten features
    x = tf.keras.layers.Dropout(0.3)(x)               # Prevent overfitting
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base_model

def unfreeze_model(model, base_model):
    # FINE-TUNING: Unfreeze top layers of EfficientNet for more accuracy
    base_model.trainable = True
    # Only unfreeze last 20 layers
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
            desc: "🚀 TRAINING SCRIPT — The main script you run! Handles checkpoints (resume if stopped), TensorBoard logging, early stopping (stops if model stops improving), and two-phase training (initial + fine-tuning).",
            code: `# train.py — Run this to start training!
# Command: python src/train.py

import os, tensorflow as tf
from config import *
from data_loader import get_datasets
from model import build_model, unfreeze_model

# ── 1. Load data ──────────────────────────────────────────
train_ds, val_ds, class_names = get_datasets()

# Save class names to labels.txt for mobile app
os.makedirs("tflite_model", exist_ok=True)
with open(LABELS_PATH, "w") as f:
    f.write("\\n".join(class_names))
print(f"✅ Classes: {class_names}")

# ── 2. Build model ────────────────────────────────────────
model, base_model = build_model()

# ── 3. CHECKPOINT SETUP — Resume if training was interrupted ──
checkpoint = tf.train.Checkpoint(model=model)
manager   = tf.train.CheckpointManager(checkpoint, CHECKPOINT_DIR, max_to_keep=5)

start_epoch = 0
if manager.latest_checkpoint:
    checkpoint.restore(manager.latest_checkpoint)
    # Read which epoch we left off at
    ckpt_num   = manager.latest_checkpoint.split("-")[-1]
    start_epoch = int(ckpt_num) * CHECKPOINT_FREQ
    print(f"🔁 Resumed from checkpoint! Starting at epoch {start_epoch}")
else:
    print("🆕 Starting fresh training")

# ── 4. Callbacks ──────────────────────────────────────────
callbacks = [
    # Save to TensorBoard logs
    tf.keras.callbacks.TensorBoard(log_dir=LOG_DIR),
    # Stop early if val_accuracy hasn't improved in 10 epochs
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=10, restore_best_weights=True),
    # Save checkpoint every CHECKPOINT_FREQ epochs
    tf.keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: manager.save() if (epoch+1) % CHECKPOINT_FREQ == 0 else None
    ),
]

# ── 5. Phase 1: Train only the top layers ─────────────────
print("\\n🏋️  Phase 1: Training classifier head...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    initial_epoch=start_epoch,
    callbacks=callbacks
)

# ── 6. Phase 2: Fine-tune EfficientNet layers ─────────────
print("\\n🔧 Phase 2: Fine-tuning EfficientNet layers...")
model = unfreeze_model(model, base_model)
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS + 20,
    initial_epoch=EPOCHS,
    callbacks=callbacks
)

# ── 7. Save final model ───────────────────────────────────
model.save(SAVED_MODEL_DIR)
print(f"\\n✅ Model saved to: {SAVED_MODEL_DIR}")
print("➡️  Next step: run python src/convert_tflite.py")`,
          },
          {
            name: "convert_tflite.py",
            type: "file",
            key: "convert",
            desc: "📱 CONVERTER — Takes your saved model and converts it to TFLite format for mobile apps. Also applies quantization (INT8) which makes the model 4x smaller and faster on phones with minimal accuracy loss.",
            code: `# convert_tflite.py — Convert to mobile-ready TFLite
# Command: python src/convert_tflite.py

import tensorflow as tf, numpy as np
from config import *

print("📦 Loading saved model...")
model = tf.saved_model.load(SAVED_MODEL_DIR)

# ── Option A: Standard conversion (larger, more accurate) ──
converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
tflite_model = converter.convert()

# ── Option B: INT8 Quantization (recommended for mobile) ──
# Makes file ~4x smaller, runs faster, uses less battery
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Load a small sample of your data for calibration
def representative_data_gen():
    dataset = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR, image_size=(IMG_SIZE, IMG_SIZE), batch_size=1)
    for images, _ in dataset.take(100):  # Use 100 samples
        yield [tf.cast(images, tf.float32) / 255.0]

converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.uint8
converter.inference_output_type = tf.uint8

tflite_model = converter.convert()

# Save .tflite file
with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_model)

size_mb = len(tflite_model) / 1_000_000
print(f"✅ TFLite model saved: {TFLITE_PATH}")
print(f"📊 Model size: {size_mb:.2f} MB")
print(f"🏷️  Labels file: {LABELS_PATH}")
print("\\n🎉 Ready to integrate into Android or iOS!")`,
          },
          {
            name: "evaluate.py",
            type: "file",
            key: "evaluate",
            desc: "📊 EVALUATE — Tests your trained model on the test set and shows accuracy, confusion matrix, and per-class precision/recall. Run this AFTER training to get final performance numbers.",
            code: `# evaluate.py — Test your model's final performance
# Command: python src/evaluate.py

import tensorflow as tf
import numpy as np, os
from config import *

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)
test_ds = test_ds.map(lambda x, y: (tf.cast(x, tf.float32)/255.0, y))
class_names = test_ds.class_names

# Load trained model
model = tf.keras.models.load_model(SAVED_MODEL_DIR)

# Evaluate
results = model.evaluate(test_ds)
print(f"\\n✅ Test Accuracy: {results[1]*100:.2f}%")
print(f"   Test Loss:     {results[0]:.4f}")

# Per-class breakdown
y_true, y_pred = [], []
for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

print("\\n📊 Per-class accuracy:")
for i, name in enumerate(class_names):
    mask = np.array(y_true) == i
    acc  = np.mean(np.array(y_pred)[mask] == i) * 100
    print(f"   {name:15s}: {acc:.1f}%")`,
          },
        ],
      },
      {
        name: "requirements.txt",
        type: "file",
        key: "requirements",
        desc: "📋 DEPENDENCIES — Lists all Python packages needed. Run: pip install -r requirements.txt to install everything at once.",
        code: `tensorflow>=2.13.0
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
Pillow>=10.0.0`,
      },
      {
        name: "README.md",
        type: "file",
        key: "readme",
        desc: "📖 README — Instructions for your project. Documents how to set up, train, and convert. Good habit to write this so future-you (or teammates) know how to use the project.",
        code: `# EfficientNet TFLite Project

## Setup
pip install -r requirements.txt

## Prepare Data
Put images in dataset/train/, dataset/val/, dataset/test/
Each subfolder = one class (e.g. cats/, dogs/)

## Train
python src/train.py
# View live training: tensorboard --logdir=logs

## Convert to TFLite
python src/convert_tflite.py

## Output
tflite_model/model.tflite  ← Add this to your Android/iOS app
tflite_model/labels.txt    ← Class names for your app`,
      },
    ],
  },
];

const FILE_COLORS = {
  folder: "#3B82F6",
  file: "#6B7280",
  config: "#F59E0B",
  data_loader: "#10B981",
  model: "#8B5CF6",
  train: "#EF4444",
  convert: "#F97316",
  evaluate: "#06B6D4",
  requirements: "#84CC16",
  readme: "#EC4899",
};

const PHASE_STEPS = [
  { icon: "1️⃣", label: "Prepare Data", desc: "Organize 150k images into train/val/test folders", color: "#3B82F6" },
  { icon: "2️⃣", label: "Install Deps", desc: "pip install -r requirements.txt", color: "#8B5CF6" },
  { icon: "3️⃣", label: "Configure", desc: "Edit config.py — set your class count, image size, epochs", color: "#F59E0B" },
  { icon: "4️⃣", label: "Train Model", desc: "python src/train.py — checkpoints save automatically!", color: "#EF4444" },
  { icon: "5️⃣", label: "Evaluate", desc: "python src/evaluate.py — check accuracy on test set", color: "#10B981" },
  { icon: "6️⃣", label: "Convert", desc: "python src/convert_tflite.py — get model.tflite", color: "#F97316" },
  { icon: "7️⃣", label: "Mobile App", desc: "Add model.tflite + labels.txt to Android/iOS project", color: "#06B6D4" },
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
          display: "flex",
          alignItems: "flex-start",
          gap: 6,
          padding: "5px 8px",
          borderRadius: 6,
          cursor: "pointer",
          background: selected ? "#1E293B" : "transparent",
          marginBottom: 2,
          transition: "background 0.15s",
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
          margin: "4px 0 6px 24px",
          padding: "10px 14px",
          background: "#0F172A",
          borderLeft: `3px solid ${color}`,
          borderRadius: "0 8px 8px 0",
        }}>
          <p style={{ color: "#CBD5E1", fontSize: 13, margin: 0, lineHeight: 1.6 }}>{node.desc}</p>
          {hasCode && (
            <pre style={{
              marginTop: 10,
              padding: "10px 12px",
              background: "#020617",
              borderRadius: 6,
              fontSize: 11.5,
              color: "#A5F3FC",
              overflowX: "auto",
              lineHeight: 1.6,
              maxHeight: 280,
              overflowY: "auto",
            }}>
              <code>{node.code}</code>
            </pre>
          )}
        </div>
      )}

      {hasChildren && open && (
        <div>
          {node.children.map((child, i) => (
            <FileNode key={i} node={child} depth={depth + 1} />
          ))}
        </div>
      )}
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("structure");

  return (
    <div style={{
      minHeight: "100vh",
      background: "#0B1120",
      color: "#E2E8F0",
      fontFamily: "'Inter', system-ui, sans-serif",
      padding: "24px 16px",
    }}>
      <div style={{ maxWidth: 860, margin: "0 auto" }}>

        {/* Header */}
        <div style={{ marginBottom: 28, textAlign: "center" }}>
          <div style={{ fontSize: 36, marginBottom: 8 }}>🤖⚡📱</div>
          <h1 style={{ margin: 0, fontSize: 24, fontWeight: 700, color: "#F1F5F9" }}>
            EfficientNet → TFLite
          </h1>
          <p style={{ margin: "8px 0 0", color: "#94A3B8", fontSize: 14 }}>
            Complete project structure for training on 150k images & deploying to mobile
          </p>
        </div>

        {/* Tabs */}
        <div style={{ display: "flex", gap: 8, marginBottom: 20 }}>
          {[
            { id: "structure", label: "📂 File Structure" },
            { id: "workflow", label: "🗺️ Workflow" },
            { id: "tips", label: "💡 Beginner Tips" },
          ].map(tab => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              style={{
                padding: "8px 16px",
                borderRadius: 8,
                border: "none",
                cursor: "pointer",
                fontSize: 13,
                fontWeight: 600,
                background: activeTab === tab.id ? "#3B82F6" : "#1E293B",
                color: activeTab === tab.id ? "white" : "#94A3B8",
                transition: "all 0.15s",
              }}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* File Structure Tab */}
        {activeTab === "structure" && (
          <div>
            <div style={{
              background: "#111827",
              border: "1px solid #1E293B",
              borderRadius: 12,
              padding: "16px 12px",
              marginBottom: 16,
            }}>
              <p style={{ color: "#64748B", fontSize: 12, margin: "0 0 12px 0", padding: "0 8px" }}>
                👆 Click any file or folder to see what it does and view its code
              </p>
              {fileStructure.map((node, i) => (
                <FileNode key={i} node={node} depth={0} />
              ))}
            </div>

            <div style={{
              background: "#111827",
              border: "1px solid #1E293B",
              borderRadius: 12,
              padding: 16,
            }}>
              <h3 style={{ margin: "0 0 12px 0", fontSize: 14, color: "#F1F5F9" }}>📊 Dataset Split (150,000 images)</h3>
              <div style={{ display: "flex", gap: 8 }}>
                {[
                  { label: "Train", count: "105,000", pct: 70, color: "#3B82F6" },
                  { label: "Val", count: "30,000", pct: 20, color: "#8B5CF6" },
                  { label: "Test", count: "15,000", pct: 10, color: "#10B981" },
                ].map(s => (
                  <div key={s.label} style={{
                    flex: 1, background: "#0F172A", borderRadius: 8, padding: "12px",
                    borderTop: `3px solid ${s.color}`
                  }}>
                    <div style={{ fontSize: 12, color: "#64748B", marginBottom: 4 }}>{s.label}</div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: s.color }}>{s.pct}%</div>
                    <div style={{ fontSize: 12, color: "#94A3B8" }}>{s.count} imgs</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Workflow Tab */}
        {activeTab === "workflow" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {PHASE_STEPS.map((step, i) => (
              <div key={i} style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 14,
                background: "#111827",
                border: "1px solid #1E293B",
                borderRadius: 10,
                padding: "14px 16px",
              }}>
                <div style={{
                  fontSize: 22,
                  flexShrink: 0,
                  width: 40, height: 40,
                  display: "flex", alignItems: "center", justifyContent: "center",
                  background: `${step.color}22`,
                  borderRadius: 8,
                  border: `1px solid ${step.color}44`,
                }}>
                  {step.icon}
                </div>
                <div style={{ flex: 1 }}>
                  <div style={{ fontWeight: 700, color: step.color, fontSize: 14 }}>{step.label}</div>
                  <div style={{ color: "#94A3B8", fontSize: 13, marginTop: 3 }}>{step.desc}</div>
                </div>
                {i < PHASE_STEPS.length - 1 && (
                  <div style={{ position: "absolute", left: 34, fontSize: 10, color: "#334155" }}>▼</div>
                )}
              </div>
            ))}

            <div style={{
              background: "#0F2A1A",
              border: "1px solid #166534",
              borderRadius: 10,
              padding: "14px 16px",
              marginTop: 4,
            }}>
              <div style={{ color: "#4ADE80", fontWeight: 700, fontSize: 14, marginBottom: 6 }}>
                🔁 Checkpoint System — How It Works
              </div>
              <p style={{ color: "#86EFAC", fontSize: 13, margin: 0, lineHeight: 1.7 }}>
                Every 5 epochs, train.py saves your model weights to the <code>checkpoints/</code> folder.
                If training stops (power cut, crash, etc.), just run <code>python src/train.py</code> again —
                it automatically detects the latest checkpoint and resumes from where it left off.
                You never have to restart from scratch! 🎉
              </p>
            </div>
          </div>
        )}

        {/* Tips Tab */}
        {activeTab === "tips" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {[
              {
                icon: "🖼️", title: "Image Requirements",
                tip: "EfficientNetB0 needs 224×224 px images. Your data_loader.py auto-resizes everything. For better accuracy, try EfficientNetB3 (300×300) or B4 (380×380) — but they need more GPU memory."
              },
              {
                icon: "⏱️", title: "Training Time Estimate",
                tip: "With 150k images and 50 epochs: ~2–6 hours on a GPU (Google Colab free tier works!), or ~24+ hours on CPU only. Highly recommend using Google Colab or Kaggle Notebooks for free GPU."
              },
              {
                icon: "📈", title: "What is an Epoch?",
                tip: "One epoch = the model sees ALL 150k training images once. With 50 epochs, it sees each image 50 times, learning a little more each pass. Watch val_accuracy in TensorBoard — when it stops growing, training is done."
              },
              {
                icon: "🧊", title: "Transfer Learning Explained",
                tip: "EfficientNetB0 was already trained on 1,000,000 images (ImageNet). It already knows edges, textures, shapes. We freeze those layers (keep the knowledge) and just teach the final layer YOUR categories. Saves weeks of training!"
              },
              {
                icon: "📱", title: "Using .tflite in Android",
                tip: "Add model.tflite to your Android assets/ folder. Use the TensorFlow Lite Android library (tflite-task-vision). It has ready-made ImageClassifier class that loads the model and labels.txt automatically."
              },
              {
                icon: "🍎", title: "Using .tflite in iOS",
                tip: "Add model.tflite to your Xcode project. Use TensorFlowLiteSwift pod. Alternatively, convert to CoreML format using coremltools for native iOS performance."
              },
              {
                icon: "🐛", title: "Common Beginner Mistakes",
                tip: "1) Don't mix classes across train/val/test — each image in only one split. 2) Balance your classes — equal images per category. 3) Don't look at test set results until training is fully done. 4) Always normalize pixels (divide by 255)!"
              },
            ].map((tip, i) => (
              <div key={i} style={{
                background: "#111827",
                border: "1px solid #1E293B",
                borderRadius: 10,
                padding: "14px 16px",
              }}>
                <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
                  <span style={{ fontSize: 20, flexShrink: 0 }}>{tip.icon}</span>
                  <div>
                    <div style={{ fontWeight: 700, color: "#F1F5F9", fontSize: 14, marginBottom: 5 }}>{tip.title}</div>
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
