import struct
from array import array
import numpy as np

from perceptron import Model, Fn
import matplotlib

matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt

with open('train-labels.idx1-ubyte', 'rb') as file:
    magic, size = struct.unpack(">II", file.read(8))
    if magic != 2049:
        raise ValueError('Magic number mismatch, expected 2049, got {}'.format(magic))
    labels = np.array(array("B", file.read()))

with open('train-images.idx3-ubyte', 'rb') as file:
    magic, size, rows, cols = struct.unpack(">IIII", file.read(16))
    if magic != 2051:
        raise ValueError('Magic number mismatch, expected 2051, got {}'.format(magic))
    image_data = np.array(array("B", file.read())) / 255.0

arr = np.zeros((size, 28 * 28 + 1))
arr[:, :1] = labels.reshape(size, 1)
arr[:, 1:] = image_data.reshape(size, 28 * 28)

indices = np.random.permutation(size)
A = arr[indices, 1:]
T = arr[indices, :1]
one_hot = np.zeros((len(T), 10))
one_hot[np.arange(len(T)), T.flatten().astype(int)] = 1

model = Model.init_rng(
    28 * 28,
    [128, True, Fn.ReLU],
    [64, True, Fn.ReLU],
    [10, True, Fn.SOFTMAX],
)

TrN = 50_000
TeN = 60_000
errors = model.train(A[:TrN, :], one_hot[:TrN, :], lr=0.01, stop_at=0.01, verbose=10, batch_size=1000)
plt.plot(errors)
plt.show()


res = model.activate(A[:TeN, :])
predicted = np.argmax(res, axis=1)
accuracy = np.mean(predicted == T[:TeN, :].flatten())
print(accuracy)
