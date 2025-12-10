# Fitness on train+val
train_val_ds = train_ds.concatenate(val_ds)
print("Train+Val evaluation:")
model.evaluate(train_val_ds)

print("Test evaluation (overall):")
model.evaluate(test_ds)
