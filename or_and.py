from perceptron import Model, Fn
import numpy as np

model = Model.init_rng(
    2,
    [
        [2, True, Fn.TANH],
        [1, True, Fn.SIGM],
    ]
)
print(model)

# OR
A = np.array(
    [
        [0, 0, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ]

)

# # AND
# A = np.array(
#     [
#         [0, 0, 0],
#         [1, 0, 0],
#         [0, 1, 0],
#         [1, 1, 1],
#     ]
#
# )




in_ = A[:, :2]
target = A[:, 2:]
err = model.train(in_, target, 0.5, 1000, verbose=50)
# print(f'{err=}')

r = model.activate(in_)
print(f'{r=}')

print(f'{model=}')

