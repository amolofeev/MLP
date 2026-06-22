from perceptron import Model, Fn
import numpy as np

A = np.array(
    [
        # none
        [
            0, 0, 0,
            0, 0, 0,
            0, 0, 0,
        ],
        # horizontal
        [
            1, 1, 1,
            0, 0, 0,
            0, 0, 0,
        ],
        [
            0, 0, 0,
            1, 1, 1,
            0, 0, 0,
        ],
        [
            0, 0, 0,
            0, 0, 0,
            1, 1, 1,
        ],
        # vertical
        [
            1, 0, 0,
            1, 0, 0,
            1, 0, 0,
        ],
        [
            0, 1, 0,
            0, 1, 0,
            0, 1, 0,
        ],
        [
            0, 0, 1,
            0, 0, 1,
            0, 0, 1,
        ],
        # both
        [
            1, 1, 1,
            1, 0, 0,
            1, 0, 0,
        ],
        [
            1, 1, 1,
            0, 1, 0,
            0, 1, 0,
        ],
        [
            1, 1, 1,
            0, 0, 1,
            0, 0, 1,
        ],

        [
            1, 0, 0,
            1, 1, 1,
            1, 0, 0,
        ],
        [
            0, 1, 0,
            1, 1, 1,
            0, 1, 0,
        ],
        [
            0, 0, 1,
            1, 1, 1,
            0, 0, 1,
        ],

        [
            1, 0, 0,
            1, 0, 0,
            1, 1, 1,
        ],
        [
            0, 1, 0,
            0, 1, 0,
            1, 1, 1,
        ],
        [
            0, 0, 1,
            0, 0, 1,
            1, 1, 1,
        ],

    ]
)

TARGET = np.array([
    # none
    [0, 0],
    # horizontal
    [1, 0],
    [1, 0],
    [1, 0],
    # vertical
    [0, 1],
    [0, 1],
    [0, 1],
    # both
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1],
    [1, 1],
])
print(TARGET.shape)
model = Model.init_rng(
    9,
    [3, True, Fn.TANH],
    [3, True, Fn.TANH],
    [2, True, Fn.SIGM],
)

print(model)

err = model.train(A, TARGET, lr=0.5, stop_at=.001, verbose=100)
r = model.activate(A)
print(f'{r=}')
# print(model)

rr = np.full_like(r, np.nan)
surness = 0.1
rr[r <= surness] = 0
rr[r >= 1 - surness] = 1
print(f'{rr=}')

import matplotlib
matplotlib.use('Qt5Agg')  # или 'Qt5Agg'
import matplotlib.pyplot as plt
plt.plot(err)
plt.show()

# print(list(map(float, err)))