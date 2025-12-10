import numpy as np

# Collect all test images and labels
x_test = []
y_test = []
for batch_x, batch_y in test_ds:
    x_test.append(batch_x.numpy())
    y_test.append(batch_y.numpy())

x_test = np.concatenate(x_test, axis=0)
y_test = np.concatenate(y_test, axis=0).reshape(-1)

# Predictions
y_pred_prob = model.predict(x_test).ravel()
y_pred = (y_pred_prob >= 0.5).astype("int32")

# Mask for each class
yes_mask = (y_test == 1)
no_mask = (y_test == 0)

yes_acc = (y_pred[yes_mask] == y_test[yes_mask]).mean()
no_acc = (y_pred[no_mask] == y_test[no_mask]).mean()

print(f"Test accuracy YES class: {yes_acc:.4f}")
print(f"Test accuracy NO  class: {no_acc:.4f}")
