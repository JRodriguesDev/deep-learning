import pandas as pd
import numpy as np
import pickle as pk
import matplotlib.pyplot as plt
from math import ceil

from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input # type: ignore
from tensorflow.keras.models import Sequential # type: ignore

with open('./db/pre_processed/processed.pkl', mode='rb') as f:
    X_train, X_test, Y_train, Y_test = pk.load(f)

steps_per_epoch = ceil(len(X_train) / 32)

dataGen = ImageDataGenerator(
    rotation_range = 10,
    width_shift_range = 0.1,
    height_shift_range = 0.1,
    zoom_range = 0.1,
    horizontal_flip = True,
    fill_mode = 'nearest'
)

dataGen.fit(X_train)

model = Sequential([
    Input(shape=(28, 28, 1)),
    Conv2D(32, (3,3), activation = 'relu'),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation = 'relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(128, activation = 'relu'),
    Dense(128, activation = 'relu'),
    Dense(10, activation = 'softmax')
])

model.compile(optimizer = 'adam', loss='sparse_categorical_crossentropy', metrics = ['accuracy'])

model.fit(dataGen.flow(X_train, Y_train, batch_size = 32), epochs = 30, steps_per_epoch = steps_per_epoch, validation_data = (X_test, Y_test))

#model.save('./db/models/neurals_network.keras')
model.export('./db/models/neurals_folder')