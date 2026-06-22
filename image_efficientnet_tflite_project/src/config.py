# CONFIG FILE - All your settings in one place. Change image size, 
#               batch size, learning rate, number of epochs HERE.
#               Never harcod numbers in other files!



# === PATHS ===
TRAIN_DIR       = "dataset/train"
VAL_DIR         = "dataset/val"
TEST_DIR        = "dataset/test"
CHECKPOINT_DIR  = "checkpoints/ckpt"
SAVED_MODEL_DIR = "saved_model"
TFLITE_PATH     = "tflite_model/model.tflite"
LABELS_PATH     = "tflite_model/labels.txt"
LOG_DIR         = "logs"

# === MODEL SETTINGS ===
IMG_SIZE    = 224   # EfficientNetB0 needs 224x224 pixels
BATCH_SIZE  = 32    # How many images to process at once
EPOCHS      = 50    # Max number of traininng rounds
NUM_CLASSES = 3     # How mant categories (cats, dogs, birds = 3)

# === TRAINING SETTINGS ===
LEARNING_RATE   = 0.001     # How fast the model learns
FINE_TUNE       = 0.0001    # Slower rate for the fine-tuning
CHECKPOINT_FREQ = 5         # Save checkpoint every 5 epochs