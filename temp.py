# 2) Split temp_ds into val and test (50/50 of 30% -> 15%/15%)
temp_batches = tf.data.experimental.cardinality(temp_ds)
val_ds = temp_ds.take(temp_batches // 2)
test_ds = temp_ds.skip(temp_batches // 2)

#Optional : performance optimizations
AUTOTUNE = tf.data.AUTOTUNE #implementation for model hyper parameters
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch #prefetch is used to load data into memory before it is even needed, improving the performance
test_ds = test_ds.prefetch(AUTOTUNE)
