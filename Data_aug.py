data_augmentation = keras.Sequential(
	[
	layers.RandomFlip("horizontal"),
	layers.RandomRotation(0.05),
	layers.RandomZoom(0.1)
	]
)

normalization_layer = layers.Rescaling(1./255)
