import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping #type: ignore
from src.crnn import CRNN

def main():
    X_train = np.load("datasets/processed/X_train.npy")
    y_train = np.load("datasets/processed/y_train.npy")
    X_val = np.load("datasets/processed/X_eval.npy")
    y_val = np.load("datasets/processed/y_eval.npy")

    model = CRNN()
    model.build(input_shape=(None, 64, 16, 1))
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # Save the best model based on validation loss
    checkpoint = ModelCheckpoint(
        "best_crnn_model.h5",  # save as HDF5
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    # Stop training early if validation loss doesn't improve
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,  # stop after 5 epochs without improvement
        verbose=1,
        restore_best_weights=True
    )

    # Train with callbacks
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=128,
        epochs=100,  # can increase since early stop will handle stopping
        callbacks=[checkpoint, early_stop]
    )

    convert_to_tflite()

def convert_to_tflite(model_path="best_crnn_model.h5", tflite_path="crnn_exhale_model.tflite"):
    # Load the Keras model
    model = tf.keras.models.load_model(model_path, compile=False)

    # Convert to TFLite with optimization (quantization)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic range quantization
    tflite_model = converter.convert()

    # Save the TFLite model
    with open(tflite_path, "wb") as f:
        f.write(tflite_model)
    print(f"TFLite model saved at: {tflite_path}")

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # disables GPU
    main()
    