import tensorflow as tf
from tensorflow.keras import layers, models #type: ignore

class CRNN(tf.keras.Model):
    def __init__(self, n_mels=64, n_frames=16):
        super(CRNN, self).__init__()
        # Conv layers
        self.conv1 = layers.Conv2D(32, (3,3), activation='relu', padding='same')
        self.bn1   = layers.BatchNormalization()
        self.pool1 = layers.MaxPool2D((2,2))
        
        self.conv2 = layers.Conv2D(64, (3,3), activation='relu', padding='same')
        self.bn2   = layers.BatchNormalization()
        self.pool2 = layers.MaxPool2D((2,2))
        
        # Reshape for RNN
        self.reshape = layers.Reshape((-1, 64))  # time × features
        
        # RNN
        self.gru = layers.GRU(64, return_sequences=False)
        
        # Output
        self.dense = layers.Dense(1, activation='sigmoid')
    
    def call(self, inputs, training=False, mask=None):
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = self.pool2(x)
        x = self.reshape(x)
        x = self.gru(x)
        return self.dense(x)
    
    