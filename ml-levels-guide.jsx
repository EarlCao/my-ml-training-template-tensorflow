import { useState } from "react";

const LEVELS = {
  beginner: { label: "Beginner", color: "#22C55E", bg: "#052E16", border: "#166534", icon: "🌱" },
  intermediate: { label: "Intermediate", color: "#F59E0B", bg: "#1C1500", border: "#92400E", icon: "⚡" },
  senior: { label: "Senior / Production", color: "#EF4444", bg: "#1C0A0A", border: "#991B1B", icon: "🔥" },
};

const CATEGORIES = [
  {
    name: "📦 Data Pipeline",
    items: [
      {
        level: "beginner",
        title: "image_dataset_from_directory",
        desc: "Reads images from folders. Simple and works great for small datasets.",
        why: "You already have this. It's fine for datasets under ~50k images on a fast SSD.",
        code: `train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/train", batch_size=32, image_size=(224, 224)
)`,
      },
      {
        level: "intermediate",
        title: "TFRecord Pipeline",
        why: "For 150k+ images, reading raw JPEGs from disk becomes the bottleneck. TFRecords pack images into binary files that load 3–5x faster. Worth the effort for large datasets.",
        desc: "Convert dataset into TFRecord binary files for much faster I/O during training.",
        code: `# create_tfrecords.py — run once, then train is faster forever
import tensorflow as tf

def image_to_tfrecord(image_path, label):
    image = tf.io.read_file(image_path)
    return tf.train.Example(features=tf.train.Features(feature={
        "image": tf.train.Feature(bytes_list=tf.train.BytesList(value=[image.numpy()])),
        "label": tf.train.Feature(int64_list=tf.train.Int64List(value=[label]))
    }))

# Loading TFRecords during training
def parse_tfrecord(example_proto):
    features = tf.io.parse_single_example(example_proto, {
        "image": tf.io.FixedLenFeature([], tf.string),
        "label": tf.io.FixedLenFeature([], tf.int64),
    })
    image = tf.image.decode_jpeg(features["image"], channels=3)
    image = tf.image.resize(image, [224, 224]) / 255.0
    label = tf.one_hot(features["label"], depth=NUM_CLASSES)
    return image, label

train_ds = tf.data.TFRecordDataset("data/train.tfrecord")
    .map(parse_tfrecord, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(5000).batch(32).prefetch(tf.data.AUTOTUNE)`,
      },
      {
        level: "intermediate",
        title: "Advanced Augmentation (MixUp + CutMix)",
        why: "Basic flips and rotations help, but MixUp and CutMix are proven to boost accuracy by 2–5% on most tasks. They force the model to learn from blended or partially hidden images.",
        desc: "MixUp blends two images together. CutMix replaces a patch from one image with another. Both regularize the model much better than basic augmentation.",
        code: `# MixUp — blend two images and their labels
def mixup(image1, label1, image2, label2, alpha=0.2):
    lam = tf.random.uniform([], 0, alpha)  # mixing coefficient
    mixed_image = lam * image1 + (1 - lam) * image2
    mixed_label = lam * label1 + (1 - lam) * label2
    return mixed_image, mixed_label

# CutMix — cut a patch from image2, paste into image1
def cutmix(image1, label1, image2, label2, alpha=1.0):
    H, W = 224, 224
    lam = tf.random.uniform([])
    # Random bounding box
    cut_h = tf.cast(H * tf.sqrt(1 - lam), tf.int32)
    cut_w = tf.cast(W * tf.sqrt(1 - lam), tf.int32)
    cx = tf.random.uniform([], 0, W, dtype=tf.int32)
    cy = tf.random.uniform([], 0, H, dtype=tf.int32)
    x1 = tf.clip_by_value(cx - cut_w // 2, 0, W)
    y1 = tf.clip_by_value(cy - cut_h // 2, 0, H)
    # Apply cut (simplified version)
    mask = tf.ones([cut_h, cut_w, 3])
    lam_actual = 1 - (cut_h * cut_w) / (H * W)
    mixed_label = lam_actual * label1 + (1 - lam_actual) * label2
    return mixed_image, mixed_label

# RandAugment — automatically searches best augmentation policies
rand_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomContrast(0.2),
    tf.keras.layers.RandomTranslation(0.1, 0.1),
])`,
      },
      {
        level: "senior",
        title: "DVC — Data Version Control",
        why: "When your dataset changes over time (you add more videos, fix labeling errors), you need to track WHICH dataset produced WHICH model. DVC does for datasets what Git does for code. Absolutely critical in production.",
        desc: "Track dataset versions just like Git tracks code. Know exactly which data produced which model. Essential for reproducibility.",
        code: `# Terminal setup — run once
pip install dvc
dvc init
dvc remote add -d myremote s3://my-bucket/dvc-storage

# Track your dataset
dvc add dataset/raw_videos/
git add dataset/raw_videos.dvc .gitignore
git commit -m "Add v1 video dataset (150k videos)"

# Later — when dataset changes (v2)
dvc add dataset/raw_videos/
git commit -m "Add v2 dataset — fixed mislabeled fighting class"

# Reproduce exact dataset used for any model
git checkout <commit-hash>
dvc pull   # downloads that exact version of the dataset`,
      },
    ],
  },
  {
    name: "🧠 Model & Training",
    items: [
      {
        level: "beginner",
        title: "model.fit() with basic callbacks",
        desc: "Simple training loop. TensorFlow manages everything automatically.",
        why: "You already have this. Perfect starting point — handles backprop, metrics, and callbacks automatically.",
        code: `model.fit(train_ds, validation_data=val_ds,
    epochs=50, callbacks=[early_stopping, tensorboard])`,
      },
      {
        level: "intermediate",
        title: "Mixed Precision Training (float16)",
        why: "Modern GPUs (NVIDIA T4, A100, RTX series) have special hardware for float16 math. Enabling this makes training 2–3x faster and uses half the GPU memory — for free. Almost no accuracy loss.",
        desc: "Use float16 instead of float32 for computations. 2–3x faster on modern GPUs with almost no accuracy loss.",
        code: `# Add at the TOP of train.py, before building the model
from tensorflow.keras import mixed_precision

# Enable mixed precision globally
mixed_precision.set_global_policy("mixed_float16")

# Your model build stays the same — TF handles it automatically
model, base_model = build_model()

# NOTE: final Dense layer output should stay float32
# In model.py, change the output layer to:
outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax",
    dtype="float32")(x)  # ← add dtype="float32" here`,
      },
      {
        level: "intermediate",
        title: "Custom Training Loop (GradientTape)",
        why: "model.fit() is a black box. GradientTape gives you full control: gradient clipping, custom loss weighting, logging anything you want, or implementing research papers exactly.",
        desc: "Replace model.fit() with a manual loop. Full control over every training step — gradients, loss, logging, anything.",
        code: `optimizer = tf.keras.optimizers.Adam(learning_rate)
loss_fn   = tf.keras.losses.CategoricalCrossentropy()
train_acc = tf.keras.metrics.CategoricalAccuracy()

@tf.function  # Compile to graph for speed
def train_step(images, labels):
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = loss_fn(labels, predictions)
        # Add L2 regularization manually if needed
        loss += sum(model.losses)

    # Compute and apply gradients
    gradients = tape.gradient(loss, model.trainable_variables)

    # Gradient clipping — prevents exploding gradients
    gradients, _ = tf.clip_by_global_norm(gradients, clip_norm=1.0)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))

    train_acc.update_state(labels, predictions)
    return loss

# Training loop
for epoch in range(EPOCHS):
    for step, (images, labels) in enumerate(train_ds):
        loss = train_step(images, labels)
        if step % 100 == 0:
            print(f"Epoch {epoch} Step {step} Loss {loss:.4f}")`,
      },
      {
        level: "intermediate",
        title: "Cosine Decay + Warmup LR Schedule",
        why: "A fixed learning rate is rarely optimal. Warmup prevents unstable early training. Cosine decay smoothly reduces the LR as training progresses, consistently giving 1–3% better final accuracy than fixed LR.",
        desc: "Start LR low (warmup), peak, then smoothly decay to near-zero. Consistently beats fixed learning rates.",
        code: `import tensorflow as tf
import numpy as np

class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, max_lr, warmup_steps, total_steps):
        self.max_lr       = max_lr
        self.warmup_steps = warmup_steps
        self.total_steps  = total_steps

    def __call__(self, step):
        # Linear warmup phase
        warmup_lr = self.max_lr * (step / self.warmup_steps)

        # Cosine decay phase
        progress  = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        cosine_lr = 0.5 * self.max_lr * (1 + tf.cos(np.pi * progress))

        return tf.where(step < self.warmup_steps, warmup_lr, cosine_lr)

# Usage
steps_per_epoch = len(train_ds)
total_steps     = EPOCHS * steps_per_epoch
warmup_steps    = 5 * steps_per_epoch  # 5 epoch warmup

schedule  = WarmupCosineDecay(max_lr=0.001, warmup_steps=warmup_steps,
                               total_steps=total_steps)
optimizer = tf.keras.optimizers.Adam(learning_rate=schedule)`,
      },
      {
        level: "intermediate",
        title: "Focal Loss (Class Imbalance)",
        why: "If your dataset has 10,000 'normal' videos and only 500 'fighting' videos, the model will cheat by always predicting 'normal'. Focal Loss automatically down-weights easy/common examples and focuses on hard/rare ones.",
        desc: "Handles imbalanced datasets by making the model focus harder on rare/difficult classes instead of ignoring them.",
        code: `class FocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma  # focusing parameter (2.0 is standard)
        self.alpha = alpha  # class weight balance

    def call(self, y_true, y_pred):
        # Standard cross-entropy
        ce_loss = tf.keras.losses.categorical_crossentropy(
            y_true, y_pred, from_logits=False)

        # Focal weight — reduces loss for easy examples
        pt      = tf.exp(-ce_loss)         # probability of correct class
        focal_w = self.alpha * tf.pow(1 - pt, self.gamma)

        return focal_w * ce_loss

# Use instead of categorical_crossentropy
model.compile(
    optimizer=optimizer,
    loss=FocalLoss(gamma=2.0, alpha=0.25),
    metrics=["accuracy"]
)

# Alternative: use class_weight (simpler)
from sklearn.utils.class_weight import compute_class_weight
weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
class_weight_dict = dict(enumerate(weights))
model.fit(train_ds, class_weight=class_weight_dict, ...)`,
      },
      {
        level: "senior",
        title: "Distributed Training (Multi-GPU)",
        why: "A single GPU takes hours. With 4 GPUs and MirroredStrategy, training takes a quarter of the time. On cloud clusters (TPUs, multi-node), you scale to hundreds of GPUs. This is how companies train large models fast.",
        desc: "Train across multiple GPUs or machines simultaneously. MirroredStrategy handles gradient sync automatically.",
        code: `import tensorflow as tf

# MirroredStrategy — automatically uses all available GPUs
strategy = tf.distribute.MirroredStrategy()
print(f"Training on {strategy.num_replicas_in_sync} GPUs")

# Everything inside the strategy scope is distributed
with strategy.scope():
    model, base_model = build_model()  # model replicated on each GPU
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

# Increase batch size proportionally to number of GPUs
BATCH_SIZE = 32 * strategy.num_replicas_in_sync  # e.g. 32 × 4 = 128

# For multi-machine training (e.g. 4 machines × 4 GPUs each)
cluster_resolver = tf.distribute.cluster_resolver.TFConfigClusterResolver()
strategy = tf.distribute.MultiWorkerMirroredStrategy(cluster_resolver)

# For Google TPUs
resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu="local")
tf.config.experimental_connect_to_cluster(resolver)
tf.tpu.experimental.initialize_tpu_system(resolver)
strategy = tf.distribute.TPUStrategy(resolver)`,
      },
      {
        level: "senior",
        title: "Knowledge Distillation",
        why: "You train a big accurate 'teacher' model (EfficientNetB7), then use it to teach a tiny 'student' model (MobileNet). The student learns from soft probability outputs — not just hard labels — and gets much better than training from scratch. Used by Google, Apple for on-device models.",
        desc: "A large 'teacher' model teaches a small 'student' model. Student matches teacher's soft outputs — gets far better accuracy than training alone.",
        code: `class DistillationModel(tf.keras.Model):
    def __init__(self, student, teacher):
        super().__init__()
        self.student = student
        self.teacher = teacher

    def compile(self, optimizer, student_loss, distill_loss,
                alpha=0.1, temperature=4):
        super().compile(optimizer=optimizer)
        self.student_loss = student_loss    # standard cross-entropy
        self.distill_loss = distill_loss    # KL divergence
        self.alpha        = alpha           # balance real vs soft labels
        self.temperature  = temperature     # soften teacher predictions

    def train_step(self, data):
        images, labels = data

        # Teacher predictions (frozen, no training)
        teacher_preds = self.teacher(images, training=False)
        teacher_soft  = tf.nn.softmax(teacher_preds / self.temperature)

        with tf.GradientTape() as tape:
            student_preds = self.student(images, training=True)
            student_soft  = tf.nn.softmax(student_preds / self.temperature)

            # Loss = real label loss + soft label matching
            hard_loss = self.student_loss(labels, student_preds)
            soft_loss = self.distill_loss(teacher_soft, student_soft) * (self.temperature ** 2)
            total_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss

        gradients = tape.gradient(total_loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.student.trainable_variables))
        return {"loss": total_loss, "student_loss": hard_loss}`,
      },
      {
        level: "senior",
        title: "Quantization-Aware Training (QAT)",
        why: "Post-training quantization (what the beginner template uses) is lossy. QAT trains the model while simulating 8-bit math, so the model LEARNS to be accurate under quantization. Results in 1–3% better accuracy on mobile vs post-training quantization.",
        desc: "Simulate 8-bit math DURING training so the model learns to be accurate when quantized. Better than post-training quantization.",
        code: `import tensorflow_model_optimization as tfmot

# Load your trained full-precision model first
model = tf.keras.models.load_model(SAVED_MODEL_DIR)

# Apply quantization-aware training wrapper
qat_model = tfmot.quantization.keras.quantize_model(model)

qat_model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),  # very low LR for fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Fine-tune with quantization simulation for ~10 epochs
qat_model.fit(train_ds, validation_data=val_ds, epochs=10)

# Convert — this model was TRAINED to be quantized
converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_qat_model = converter.convert()

with open("tflite_model/model_qat.tflite", "wb") as f:
    f.write(tflite_qat_model)
# Expect 1–3% better accuracy than post-training quantization`,
      },
    ],
  },
  {
    name: "📊 Experiment Tracking",
    items: [
      {
        level: "beginner",
        title: "TensorBoard",
        why: "You already have this. Shows loss and accuracy curves in your browser.",
        desc: "Built-in TF visualization. Shows training curves in your browser.",
        code: `callbacks = [tf.keras.callbacks.TensorBoard(log_dir="logs")]
# tensorboard --logdir=logs`,
      },
      {
        level: "intermediate",
        title: "Weights & Biases (WandB)",
        why: "TensorBoard is local. WandB stores everything in the cloud, lets you compare 20 experiments side by side, share results with teammates, set alerts when training crashes, and search hyperparameters. Free tier is generous.",
        desc: "Cloud-based experiment tracker. Compare runs, log metrics, share with teammates. Industry standard at most ML teams.",
        code: `# pip install wandb
import wandb

# Initialize a run — creates a new experiment entry
wandb.init(
    project="video-efficientnet",
    name="efficientnet-b0-mixup-focal",
    config={
        "model": "EfficientNetB0",
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "lr": LEARNING_RATE,
        "augmentation": "MixUp + RandAugment",
        "loss": "FocalLoss",
    }
)

# Log metrics each epoch
for epoch in range(EPOCHS):
    # ... training step ...
    wandb.log({
        "epoch": epoch,
        "train/loss": train_loss,
        "train/accuracy": train_acc,
        "val/loss": val_loss,
        "val/accuracy": val_acc,
        "lr": optimizer.learning_rate.numpy(),
    })

    # Log sample predictions (images + labels) to WandB UI
    wandb.log({"predictions": wandb.Image(sample_img,
        caption=f"Pred: {pred_label} | True: {true_label}")})

wandb.finish()`,
      },
      {
        level: "senior",
        title: "MLflow — Full Experiment Registry",
        why: "WandB is great for experiments. MLflow adds a MODEL REGISTRY — a versioned catalogue of all your trained models with their performance metrics, so you can promote Model v3 to production knowing it beat v1 and v2.",
        desc: "Track experiments AND register production models with version history. Know exactly which model is live and why it was chosen.",
        code: `import mlflow
import mlflow.tensorflow

mlflow.set_experiment("video-classification-prod")

with mlflow.start_run(run_name="efficientnet-b0-qat-v3"):
    # Log hyperparameters
    mlflow.log_params({
        "model_arch": "EfficientNetB0",
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "augmentation": "MixUp+CutMix",
        "loss": "FocalLoss",
        "precision": "mixed_float16",
        "dataset_version": "v3-150k-balanced",
    })

    # ... training ...

    # Log final metrics
    mlflow.log_metrics({
        "test_accuracy": 0.943,
        "test_f1_macro": 0.941,
        "model_size_mb": 12.4,
        "inference_ms": 23.1,
    })

    # Save model to registry
    mlflow.tensorflow.log_model(model, "model",
        registered_model_name="VideoClassifier")

# Promote to production via API or UI
client = mlflow.MlflowClient()
client.transition_model_version_stage(
    name="VideoClassifier", version=3, stage="Production"
)`,
      },
    ],
  },
  {
    name: "🧪 Evaluation & Testing",
    items: [
      {
        level: "beginner",
        title: "model.evaluate() + accuracy",
        why: "You already have this. Good starting point.",
        desc: "Basic test accuracy. Fine for getting started.",
        code: `results = model.evaluate(test_ds)
print(f"Test Accuracy: {results[1]*100:.2f}%")`,
      },
      {
        level: "intermediate",
        title: "Full Metrics: F1, Precision, Recall, Confusion Matrix",
        why: "Accuracy is misleading on imbalanced data. If 90% of your videos are 'normal', a model that always predicts 'normal' gets 90% accuracy but is completely useless. F1-score and confusion matrix reveal the truth.",
        desc: "Report F1, Precision, Recall per class. Plot confusion matrix. Essential for imbalanced datasets.",
        code: `from sklearn.metrics import (classification_report,
    confusion_matrix, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt

# Collect all predictions
y_true, y_pred = [], []
for images, labels in test_ds:
    preds  = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

# Full per-class report
print(classification_report(y_true, y_pred, target_names=class_names))
# Shows:
# Class       Precision  Recall  F1-Score  Support
# fighting     0.94       0.91    0.92      1500
# running      0.88       0.93    0.90      1500
# sitting      0.96       0.94    0.95      1500

# Confusion matrix heatmap
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("Confusion Matrix — Test Set")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)`,
      },
      {
        level: "intermediate",
        title: "K-Fold Cross Validation",
        why: "A single train/val split can be lucky or unlucky. K-Fold trains 5 models on 5 different splits and averages the results. If you say '94% accuracy' with K-Fold, people believe you. With a single split, it could be a fluke.",
        desc: "Train 5 models on 5 different data splits and average results. Gives statistically reliable accuracy estimates.",
        code: `from sklearn.model_selection import StratifiedKFold
import numpy as np

# Get all video paths and labels
all_videos = []  # list of (path, label_index)
all_labels = []

skf    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = []

for fold, (train_idx, val_idx) in enumerate(skf.split(all_videos, all_labels)):
    print(f"\\n=== Fold {fold+1}/5 ===")

    # Build dataset for this fold
    train_vids = [all_videos[i] for i in train_idx]
    val_vids   = [all_videos[i] for i in val_idx]

    train_ds = build_dataset_from_paths(train_vids)
    val_ds   = build_dataset_from_paths(val_vids)

    # Fresh model for each fold
    model, base_model = build_model()

    history = model.fit(train_ds, validation_data=val_ds,
        epochs=EPOCHS, callbacks=callbacks, verbose=0)

    fold_acc = max(history.history["val_accuracy"])
    scores.append(fold_acc)
    print(f"Fold {fold+1} best val accuracy: {fold_acc*100:.2f}%")

print(f"\\n✅ Mean: {np.mean(scores)*100:.2f}% ± {np.std(scores)*100:.2f}%")`,
      },
      {
        level: "senior",
        title: "Unit Tests for the ML Pipeline",
        why: "In software engineering, you always test your code. ML is no different. Untested pipelines fail silently — wrong shapes, bad normalization, label mismatches. Catching these with tests saves hours of debugging failed training runs.",
        desc: "pytest tests for data pipeline, model shapes, and training steps. Catch silent bugs before wasting hours on bad training runs.",
        code: `# tests/test_pipeline.py
import pytest, numpy as np, tensorflow as tf
from src.model import build_model
from src.data_loader import get_datasets

class TestDataPipeline:
    def test_batch_shapes(self):
        train_ds, val_ds, class_names = get_datasets()
        for images, labels in train_ds.take(1):
            assert images.shape == (32, 224, 224, 3), f"Bad image shape: {images.shape}"
            assert labels.shape == (32, NUM_CLASSES), f"Bad label shape: {labels.shape}"

    def test_pixel_range(self):
        train_ds, _, _ = get_datasets()
        for images, _ in train_ds.take(1):
            assert tf.reduce_min(images) >= 0.0, "Pixels below 0"
            assert tf.reduce_max(images) <= 1.0, "Pixels above 1 — did you normalize?"

    def test_class_names_match_config(self):
        _, _, class_names = get_datasets()
        assert len(class_names) == NUM_CLASSES, \
            f"Config says {NUM_CLASSES} classes but found {len(class_names)}"

class TestModel:
    def test_output_shape(self):
        model, _ = build_model()
        dummy = tf.zeros([1, 224, 224, 3])
        output = model(dummy)
        assert output.shape == (1, NUM_CLASSES), f"Wrong output: {output.shape}"

    def test_output_is_probability(self):
        model, _ = build_model()
        dummy = tf.zeros([1, 224, 224, 3])
        output = model(dummy).numpy()
        assert abs(output.sum() - 1.0) < 1e-5, "Output doesn't sum to 1 — check activation"

# Run with: pytest tests/ -v`,
      },
    ],
  },
  {
    name: "🚀 Deployment & MLOps",
    items: [
      {
        level: "beginner",
        title: "TFLite + manual mobile integration",
        why: "You already have this. Good for a first deployment.",
        desc: "Convert to .tflite and integrate manually into Android/iOS.",
        code: `converter = tf.lite.TFLiteConverter.from_saved_model(SAVED_MODEL_DIR)
tflite_model = converter.convert()`,
      },
      {
        level: "intermediate",
        title: "FastAPI Model Serving",
        why: "Mobile isn't the only deployment target. Web apps, backend services, and APIs also need to call your model. FastAPI gives you a REST endpoint that any client (web, mobile, IoT) can call with an HTTP request.",
        desc: "Serve your model as a REST API. Any device can send an image and get a prediction back via HTTP.",
        code: `# serve.py — python serve.py
# pip install fastapi uvicorn pillow

from fastapi import FastAPI, UploadFile, File
import tensorflow as tf, numpy as np
from PIL import Image
import io

app   = FastAPI(title="Video Action Classifier")
model = tf.keras.models.load_model("saved_model")
with open("tflite_model/labels.txt") as f:
    class_names = [l.strip() for l in f.readlines()]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read and preprocess image
    contents = await file.read()
    image    = Image.open(io.BytesIO(contents)).resize((224, 224))
    arr      = np.array(image, dtype=np.float32) / 255.0
    arr      = np.expand_dims(arr, axis=0)

    # Run inference
    preds      = model.predict(arr)[0]
    class_idx  = np.argmax(preds)

    return {
        "prediction":  class_names[class_idx],
        "confidence":  float(preds[class_idx]),
        "all_scores":  {name: float(score)
                        for name, score in zip(class_names, preds)}
    }

# Run: uvicorn serve:app --host 0.0.0.0 --port 8000
# Test: curl -X POST -F "file=@test.jpg" http://localhost:8000/predict`,
      },
      {
        level: "senior",
        title: "Docker + CI/CD Pipeline",
        why: "Without Docker, 'it works on my machine' is a real problem. Docker packages your model + code + dependencies into a container that runs identically everywhere. CI/CD automatically retests and redeploys whenever you push new code.",
        desc: "Containerize training and serving. Auto-test and deploy on every code push. Standard in any production ML team.",
        code: `# Dockerfile — reproducible training environment
FROM tensorflow/tensorflow:2.13.0-gpu
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src/ ./src/
COPY config.py .
CMD ["python", "src/train.py"]

# docker build -t video-classifier-training .
# docker run --gpus all -v $(pwd)/dataset:/app/dataset video-classifier-training

---

# .github/workflows/train_and_test.yml — CI/CD
name: ML Pipeline

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Install deps
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest tests/ -v --tb=short

  convert_and_deploy:
    needs: test   # only runs if tests pass
    runs-on: ubuntu-latest
    steps:
      - name: Convert to TFLite
        run: python src/convert_tflite.py
      - name: Upload to S3
        run: aws s3 cp tflite_model/model.tflite s3://my-bucket/models/latest/`,
      },
      {
        level: "senior",
        title: "Model Monitoring (Drift Detection)",
        why: "A model that's 94% accurate today might drop to 80% in 6 months because the real world changes (new camera angles, lighting, clothing styles). Drift detection alerts you BEFORE users start getting wrong predictions.",
        desc: "Monitor production model for data drift and accuracy decay. Get alerts before users notice the model degrading.",
        code: `# monitor.py — run periodically on production data
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset
import pandas as pd

# Compare training distribution vs recent production data
train_df  = pd.read_csv("data/train_reference.csv")     # training features
prod_df   = pd.read_csv("data/production_last_week.csv") # recent inference data

# Data drift report — are input images changing?
drift_report = Report(metrics=[DataDriftPreset()])
drift_report.run(reference_data=train_df, current_data=prod_df)
drift_report.save_html("reports/drift_report.html")

# Performance degradation — if you have ground truth labels
perf_report = Report(metrics=[ClassificationPreset()])
perf_report.run(reference_data=train_df, current_data=prod_df)

# Alert if accuracy drops below threshold
summary = perf_report.as_dict()
accuracy = summary["metrics"][0]["result"]["current"]["accuracy"]
if accuracy < 0.90:
    send_alert(f"⚠️ Model accuracy dropped to {accuracy:.1%}! Retraining needed.")
    trigger_retraining_pipeline()`,
      },
    ],
  },
];

const SUMMARY = [
  { level: "beginner", adds: ["image_dataset_from_directory", "model.fit()", "Basic augmentation", "TensorBoard", "TFLite post-training quant", "Simple checkpoints"] },
  { level: "intermediate", adds: ["TFRecord pipeline (3–5× faster I/O)", "Mixed precision (2–3× faster GPU)", "MixUp + CutMix augmentation", "Focal Loss (class imbalance)", "Cosine decay + warmup LR", "Custom GradientTape loop", "F1 / Confusion Matrix", "K-Fold cross validation", "WandB experiment tracking", "FastAPI model serving"] },
  { level: "senior", adds: ["DVC (data versioning)", "Distributed / multi-GPU training", "Knowledge Distillation", "Quantization-Aware Training (QAT)", "MLflow model registry", "Unit tests (pytest)", "Docker + CI/CD pipeline", "Model drift monitoring", "ONNX export", "Gradient accumulation"] },
];

export default function App() {
  const [activeTab, setActiveTab]   = useState("compare");
  const [expandedItems, setExpanded] = useState({});
  const [filterLevel, setFilter]    = useState("all");

  const toggle = (key) => setExpanded(prev => ({ ...prev, [key]: !prev[key] }));

  return (
    <div style={{ minHeight: "100vh", background: "#0B1120", color: "#E2E8F0", fontFamily: "'Inter', system-ui, sans-serif", padding: "24px 16px" }}>
      <div style={{ maxWidth: 900, margin: "0 auto" }}>

        {/* Header */}
        <div style={{ textAlign: "center", marginBottom: 28 }}>
          <div style={{ fontSize: 34, marginBottom: 8 }}>🌱 ⚡ 🔥</div>
          <h1 style={{ margin: 0, fontSize: 22, fontWeight: 800, color: "#F1F5F9" }}>
            Beginner → Intermediate → Senior
          </h1>
          <p style={{ margin: "8px 0 0", color: "#64748B", fontSize: 13 }}>
            What to add to your training template at each level
          </p>
        </div>

        {/* Tabs */}
        <div style={{ display: "flex", gap: 8, marginBottom: 20, flexWrap: "wrap" }}>
          {[
            { id: "compare", label: "📋 Level Overview" },
            { id: "deep", label: "🔍 Deep Dive" },
          ].map(tab => (
            <button key={tab.id} onClick={() => setActiveTab(tab.id)} style={{
              padding: "8px 16px", borderRadius: 8, border: "none", cursor: "pointer",
              fontSize: 13, fontWeight: 600,
              background: activeTab === tab.id ? "#3B82F6" : "#1E293B",
              color: activeTab === tab.id ? "white" : "#94A3B8",
            }}>
              {tab.label}
            </button>
          ))}
        </div>

        {/* LEVEL OVERVIEW TAB */}
        {activeTab === "compare" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            {SUMMARY.map(s => {
              const lv = LEVELS[s.level];
              return (
                <div key={s.level} style={{
                  background: lv.bg, border: `1px solid ${lv.border}`,
                  borderRadius: 12, padding: "18px 20px",
                }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 14 }}>
                    <span style={{ fontSize: 22 }}>{lv.icon}</span>
                    <span style={{ fontSize: 17, fontWeight: 800, color: lv.color }}>{lv.label}</span>
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                    {s.adds.map((item, i) => (
                      <span key={i} style={{
                        padding: "4px 12px", borderRadius: 20,
                        background: `${lv.color}18`, color: lv.color,
                        fontSize: 12, fontWeight: 500, border: `1px solid ${lv.color}30`,
                      }}>
                        {item}
                      </span>
                    ))}
                  </div>
                </div>
              );
            })}

            {/* Priority order */}
            <div style={{ background: "#111827", border: "1px solid #1E293B", borderRadius: 12, padding: "18px 20px" }}>
              <div style={{ fontWeight: 700, color: "#F1F5F9", fontSize: 15, marginBottom: 14 }}>
                ✅ Recommended Order to Learn
              </div>
              {[
                { step: "1st", label: "Mixed Precision Training", desc: "Zero code complexity, instant 2–3× GPU speedup", color: "#F59E0B" },
                { step: "2nd", label: "WandB Experiment Tracking", desc: "Understand what's working before optimizing further", color: "#F59E0B" },
                { step: "3rd", label: "Focal Loss + Confusion Matrix", desc: "Reveal hidden class imbalance problems", color: "#F59E0B" },
                { step: "4th", label: "Cosine Decay LR Schedule", desc: "Easy accuracy boost, just replace your optimizer LR", color: "#F59E0B" },
                { step: "5th", label: "TFRecord Pipeline", desc: "Worth it once training I/O becomes the bottleneck", color: "#F59E0B" },
                { step: "6th", label: "Custom GradientTape Loop", desc: "When you need research-paper level control", color: "#EF4444" },
                { step: "7th", label: "Unit Tests + Docker", desc: "Before sharing with a team or deploying to production", color: "#EF4444" },
                { step: "8th", label: "Distributed Training", desc: "When a single GPU is genuinely too slow", color: "#EF4444" },
                { step: "9th", label: "Distillation + QAT", desc: "When mobile accuracy needs to be squeezed further", color: "#EF4444" },
                { step: "10th", label: "MLflow + Monitoring", desc: "When running multiple models in production", color: "#EF4444" },
              ].map((r, i) => (
                <div key={i} style={{
                  display: "flex", gap: 12, alignItems: "flex-start",
                  padding: "9px 0",
                  borderBottom: i < 9 ? "1px solid #1E293B" : "none"
                }}>
                  <span style={{ color: r.color, fontWeight: 700, fontSize: 12, width: 32, flexShrink: 0, paddingTop: 2 }}>
                    {r.step}
                  </span>
                  <div>
                    <span style={{ color: "#F1F5F9", fontWeight: 600, fontSize: 13 }}>{r.label}</span>
                    <span style={{ color: "#64748B", fontSize: 12, marginLeft: 8 }}>— {r.desc}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* DEEP DIVE TAB */}
        {activeTab === "deep" && (
          <div>
            {/* Level filter */}
            <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
              <span style={{ color: "#64748B", fontSize: 12, alignSelf: "center" }}>Filter:</span>
              {[{ id: "all", label: "All" }, ...Object.entries(LEVELS).map(([id, lv]) => ({ id, label: `${lv.icon} ${lv.label}` }))].map(f => (
                <button key={f.id} onClick={() => setFilter(f.id)} style={{
                  padding: "5px 12px", borderRadius: 20, border: "none", cursor: "pointer",
                  fontSize: 12, fontWeight: 600,
                  background: filterLevel === f.id ? "#3B82F6" : "#1E293B",
                  color: filterLevel === f.id ? "white" : "#94A3B8",
                }}>
                  {f.label}
                </button>
              ))}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
              {CATEGORIES.map((cat, ci) => {
                const visibleItems = cat.items.filter(
                  item => filterLevel === "all" || item.level === filterLevel
                );
                if (visibleItems.length === 0) return null;
                return (
                  <div key={ci}>
                    <div style={{ fontSize: 15, fontWeight: 700, color: "#94A3B8", marginBottom: 10, paddingBottom: 8, borderBottom: "1px solid #1E293B" }}>
                      {cat.name}
                    </div>
                    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                      {visibleItems.map((item, ii) => {
                        const lv  = LEVELS[item.level];
                        const key = `${ci}-${ii}`;
                        const open = expandedItems[key];
                        return (
                          <div key={ii} style={{
                            background: "#111827", borderRadius: 10,
                            border: `1px solid ${open ? lv.border : "#1E293B"}`,
                            overflow: "hidden", transition: "border 0.2s",
                          }}>
                            <div
                              onClick={() => toggle(key)}
                              style={{
                                display: "flex", alignItems: "center", gap: 12,
                                padding: "12px 16px", cursor: "pointer",
                              }}
                            >
                              <span style={{
                                padding: "2px 8px", borderRadius: 12, fontSize: 11,
                                background: `${lv.color}20`, color: lv.color,
                                fontWeight: 700, flexShrink: 0,
                              }}>
                                {lv.icon} {lv.label}
                              </span>
                              <span style={{ flex: 1, fontWeight: 600, fontSize: 13, color: "#F1F5F9" }}>
                                {item.title}
                              </span>
                              <span style={{ color: "#475569", fontSize: 14 }}>{open ? "▾" : "▸"}</span>
                            </div>

                            {open && (
                              <div style={{ padding: "0 16px 16px" }}>
                                <div style={{
                                  padding: "10px 14px", background: `${lv.color}10`,
                                  borderLeft: `3px solid ${lv.color}`,
                                  borderRadius: "0 8px 8px 0", marginBottom: 12,
                                }}>
                                  <div style={{ fontSize: 11, color: lv.color, fontWeight: 700, marginBottom: 4 }}>💡 WHY YOU NEED THIS</div>
                                  <p style={{ margin: 0, color: "#CBD5E1", fontSize: 13, lineHeight: 1.65 }}>{item.why}</p>
                                </div>
                                <pre style={{
                                  margin: 0, padding: "12px 14px",
                                  background: "#020617", borderRadius: 8,
                                  fontSize: 11.5, color: "#A5F3FC",
                                  overflowX: "auto", lineHeight: 1.6,
                                  maxHeight: 320, overflowY: "auto",
                                }}>
                                  <code>{item.code}</code>
                                </pre>
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
