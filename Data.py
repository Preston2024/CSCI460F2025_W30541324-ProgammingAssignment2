import tensorflow as tf
from tensorflow import keras  #keras is a API written in Python, designed for experimentation with deep learning models
from tensorflow.keras import layers

#Paths (on hopper)
DATA_DIR = "/data/csci460/BTD" #the location contains the "yes" and "no" MRI images, in other words it's a path

#Image size, batch size, Seed
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42

# 1) Train/validation split from full data
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
	DATA_DIR,
	labels = "inferred",
	label_mode = "binary",
	image_size = IMG_SIZE,
	batch_size = BATCH_SIZE,
	validation_split = 0.3, #70% train, 30% temp (val + test)
	subset = "training",
	seed = SEED,
	shuffle = TRUE
)

temp_ds = tf.keras.preprocessing.image_dataset_from_directory(
	DATA_DIR,
	labels = "inferred",
	label_mode = "binary",
	image_size = BATCH_SIZE,
	validation_split = 0.3,
	subset = "validation",
	seed = SEED,
	shuffle = True
)
