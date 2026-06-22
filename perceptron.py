from typing import Any

import numpy as np
from enum import IntEnum


class Fn(IntEnum):
    NONE = 0
    ReLU = 1
    SIGM = 2
    TANH = 3
    SOFTMAX = 4


class Model:
    model: list[Any]

    def __repr__(self):
        return str(self.model)

    @staticmethod
    def init_rng(n_in: int, *cfg):
        model = []
        for (n, b, fn) in cfg:
            shape = (n_in, n)
            match fn:
                case Fn.ReLU | Fn.SOFTMAX:  # He
                    limit = np.sqrt(2 / (n_in + n))
                case _:  # Xavier
                    limit = np.sqrt(6 / (n_in + n))
            model.append(
                [
                    shape,
                    np.random.uniform(-limit, limit, (n_in, n)),
                    np.ones(n) if b else np.zeros(n),
                    fn,
                ]
            )
            n_in = n
        m = Model()
        m.model = model
        return m

    def activate(self, input_, debug: bool = False):
        current = input_
        progress = []

        for (shape, w, b, fn) in self.model:
            z = np.dot(current, w) + b
            match fn:
                case Fn.NONE:
                    a = z
                case Fn.ReLU:
                    a = np.maximum(0, z)
                case Fn.SIGM:
                    a = 1 / (1 + np.exp(-z))
                case Fn.TANH:
                    a = np.tanh(z)
                case Fn.SOFTMAX:
                    # Softmax с численной стабильностью
                    z_shifted = z - np.max(z, axis=1, keepdims=True)
                    exp_z = np.exp(z_shifted)
                    a = exp_z / np.sum(exp_z, axis=1, keepdims=True)
                case _:
                    print(f'Unknown fn {fn}')
                    a = z
            current = a
            if debug:
                progress.append((z, a))
        if debug:
            return current, progress
        return current

    def backward(self, x, y, learning_rate):
        """Backpropagation with gradient descent"""
        # Forward pass with storing intermediate values
        output, layers = self.activate(x, debug=True)

        # Calculate gradient of loss with respect to output
        # Loss: L = (y_pred - y)^2 / 2 (MSE/2 for simpler derivatives)
        # dL/dy_pred = (y_pred - y)
        grad = output - y  # shape: (batch_size, output_dim)

        # Backward pass through layers (from output to input)
        for i in range(len(self.model) - 1, -1, -1):
            shape, w, b, fn = self.model[i]
            z, a = layers[i]  # z: pre-activation, a: activation
            match i:
                case 0:
                    pa = x  # z: pre-activation, a: activation
                case _:
                    _, pa = layers[i - 1]  # z: pre-activation, a: activation

            # Gradient through activation function
            match fn:
                case Fn.NONE | Fn.SOFTMAX:
                    grad_act = grad
                case Fn.ReLU:
                    # ReLU derivative: 1 if z>0 else 0
                    grad_act = grad * (z > 0).astype(float)
                case Fn.SIGM:
                    # Sigmoid derivative: σ(z) * (1 - σ(z))
                    sigm = 1 / (1 + np.exp(-z))
                    grad_act = grad * sigm * (1 - sigm)
                case Fn.TANH:
                    grad_act = grad * (1 - a ** 2)

            # Input to this layer (output from previous layer)
            if i == 0:
                input_to_layer = x
            else:
                input_to_layer = pa  # activation from previous layer

            # Gradients for weights and biases
            # dL/dw = (dL/da) * (da/dz) * (dz/dw) = grad_act^T * input_to_layer
            # We need to average over batch
            grad_w = np.dot(input_to_layer.T, grad_act) / len(x)
            grad_b = np.mean(grad_act, axis=0)

            # Update weights and biases
            self.model[i][1] -= learning_rate * grad_w
            self.model[i][2] -= learning_rate * grad_b

            # Pass gradient to previous layer
            # dL/d(input_to_layer) = dL/da * da/dz * dz/d(input_to_layer) = grad_act * w^T
            grad = np.dot(grad_act, w.T)

        # Calculate loss
        loss = np.mean((output - y) ** 2)
        return loss

    def train(self, a, t, lr: float = 0.1, epochs: int = 1_000_000, stop_at: float = 0.01, verbose=0, batch_size:int=100):
        """Train the model using gradient descent"""
        losses = []
        data_len = len(a)

        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(len(a))
            A_shuffled = a[indices]
            T_shuffled = t[indices]

            tloss = 0.0
            for bid, batch in enumerate(range(0, data_len, batch_size)):
                # Batch training
                tloss += self.backward(A_shuffled[batch:batch+batch_size], T_shuffled[batch:batch+batch_size], lr)
            else:
                loss = tloss/bid
            losses.append(loss)
            if verbose and epoch % verbose == 0:
                print(f"Epoch {epoch}, Loss: {loss:.6f}")
            if loss <= stop_at:
                break

        print(f"Epoch {epoch}, Loss: {loss:.6f}")

        return losses
