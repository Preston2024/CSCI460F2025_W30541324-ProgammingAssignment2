def make_model(input_shape = IMG_SIZE + (3,)):
	inputs = keras.Input(shape = input_shape)
	x = data_augmentation(inputs)
	x = normalization_layer(x)

	x = layers.Conv2D(32, 3, activation = "relu") #relu is a widely used activation function in deep learning
	x = layers.MaxPooling2D(2)(x) #pooling is used to manage a fixed number of worker processes
	x = layers.Conv2D(64, 3, activation="relu")(x)
    	x = layers.MaxPooling2D(2)(x)
    	x = layers.Conv2D(128, 3, activation="relu")(x)
    	x = layers.MaxPooling2D(2)(x)

    	x = layers.Flatten()(x)
    	x = layers.Dense(128, activation="relu")(x)
    	x = layers.Dropout(0.5)(x)
    	outputs = layers.Dense(1, activation="sigmoid")(x)

    	model = keras.Model(inputs, outputs)
    	model.compile(
        	optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        	loss="binary_crossentropy",
        	metrics=["accuracy"],
    	)
    	return model

model = make_model()
model.summary()
