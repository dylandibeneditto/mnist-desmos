import numpy as np

from PIL import Image
import sys

def load_list_from_file(path):
    with open(path, "r") as f:
        text = f.read().strip()
        eq_index = text.index("=")
        arr_text = text[eq_index+1:].strip()
        return np.array(eval(arr_text))

W1 = load_list_from_file("desmos_W1.txt")
B1 = load_list_from_file("desmos_B1.txt")
W2 = load_list_from_file("desmos_W2.txt")
B2 = load_list_from_file("desmos_B2.txt")

input_size = 784
hidden_neurons = len(B1)
output_neurons = 10


if len(sys.argv) < 2:
    raise ValueError("Provide image path: python test.py image.png")

img_path = sys.argv[1]

img = Image.open(img_path).convert("L")
img = img.resize((28, 28))

grid_28 = np.array(img, dtype=float)

X = (grid_28.flatten() / 255.0).astype(float)


H = np.zeros(hidden_neurons)

for i in range(hidden_neurons):
    start = i * input_size
    end   = (i + 1) * input_size
    w = W1[start:end]
    z = np.dot(X, w) + B1[i]
    H[i] = max(z, 0)   # ReLU

logits = np.zeros(output_neurons)

for k in range(output_neurons):
    start = k * hidden_neurons
    end   = (k + 1) * hidden_neurons
    w = W2[start:end]
    logits[k] = np.dot(H, w) + B2[k]

exp_logits = np.exp(logits - np.max(logits))
P = exp_logits / np.sum(exp_logits)

prediction = np.argmax(P)

print("Hidden layer activations:\n", H)
print("\nLogits:\n", logits)
print("\nProbabilities:\n", P)
print("\nPredicted digit:", prediction)