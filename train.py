import keras
from keras import layers
from keras.utils import to_categorical
import numpy as np

(X_train, Y_train), (X_test, Y_test) = keras.datasets.mnist.load_data()

X_train = X_train.reshape(-1, 784).astype("float32") / 255.0
X_test  = X_test.reshape(-1, 784).astype("float32") / 255.0

X_train = (X_train > 0.5).astype("float32")
X_test = (X_test > 0.5).astype("float32")

Y_train = to_categorical(Y_train, 10)
Y_test  = to_categorical(Y_test, 10)

model = keras.Sequential([
    keras.Input(shape=(784,)),
    layers.Dense(12, activation="relu"),
    layers.Dense(10, activation="softmax")
])

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.fit(X_train, Y_train, batch_size=128, epochs=20, validation_split=0.1)

acc = model.evaluate(X_test, Y_test)[1]
print("Final test accuracy:", acc)

W1, B1 = model.layers[0].get_weights()

W2, B2 = model.layers[1].get_weights()

W1_flat = W1.T.flatten()
W2_flat = W2.T.flatten()

def to_desmos_list(arr):
    return "[" + ",".join(f"{x:.8f}" for x in arr) + "]"

W1_str = "W_{1}=" + to_desmos_list(W1_flat)
B1_str = "B_{1}=" + to_desmos_list(B1)

W2_str = "W_{2}=" + to_desmos_list(W2_flat)
B2_str = "B_{2}=" + to_desmos_list(B2)

with open("desmos_W1.txt", "w") as f:
    f.write(W1_str)

with open("desmos_B1.txt", "w") as f:
    f.write(B1_str)

with open("desmos_W2.txt", "w") as f:
    f.write(W2_str)

with open("desmos_B2.txt", "w") as f:
    f.write(B2_str)


from PIL import Image
import os

def load_and_prepare_image(path):
    img = Image.open(path).convert("L")
    img = img.resize((28, 28))
    arr = np.array(img, dtype=float)
    arr = arr.reshape(784) / 255.0
    return arr

print("\n=== Testing externally supplied digit images (0.png - 9.png) ===")
for digit in range(10):
    filename = f"{digit}.png"
    if os.path.exists(filename):
        X_ext = load_and_prepare_image(filename).reshape(1, 784)
        pred = model.predict(X_ext)[0]
        print(f"Image {filename} → predicted probabilities: {pred}, predicted digit: {np.argmax(pred)}")
    else:
        print(f"{filename} not found, skipping.")

print("Export complete.")