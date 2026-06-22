# TRAINING SCRIPT - The main script you run! Handles checkpoints (resume if stopped), 
#                   TensorBoard logging, early stopping (stops if model stops improving), 
#                   and two-phase training (initial + fine-tuning).



# train.py — Run this to start training!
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
    f.write("\n".join(class_names))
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
print("\n🏋️  Phase 1: Training classifier head...")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    initial_epoch=start_epoch,
    callbacks=callbacks
)

# ── 6. Phase 2: Fine-tune EfficientNet layers ─────────────
print("\n🔧 Phase 2: Fine-tuning EfficientNet layers...")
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
print(f"\n✅ Model saved to: {SAVED_MODEL_DIR}")
print("➡️  Next step: run python src/convert_tflite.py")