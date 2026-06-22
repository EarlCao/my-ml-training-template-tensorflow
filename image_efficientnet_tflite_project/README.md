# EfficientNet TFLite Project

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
tflite_model/labels.txt    ← Class names for your app