"""
csv input format
o,h,l,c,v
348.33,351,340.51,344,51047490
344.68,347,341.27,343.74,41961140
344.11,348.64,339.57,347.43,53443260
"""
import random

import pandas as pd
import matplotlib

matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt

from perceptron import Model, Fn

df = pd.read_csv("candles.csv")

#
SHIFT = 1
WINDOW = 30
if WINDOW < SHIFT:
    WINDOW = SHIFT

df[['on', 'hn', 'ln', 'cn', 'vn']] = df[['o', 'h', 'l', 'c', 'v']] / df[['o', 'h', 'l', 'c', 'v']].shift(SHIFT)
df = df.assign(
    oh=df['on'] / df['hn'],
    hl=df['hn'] / df['ln'],
    oc=df['on'] / df['cn'],
    lc=df['ln'] / df['cn'],
    ol=df['on'] / df['ln'],
    hc=df['hn'] / df['cn'],
)

df = df.assign(
    onw=df['on'].shift(-SHIFT + 1).rolling(window=WINDOW).mean(),
    hnw=df['hn'].shift(-SHIFT + 1).rolling(window=WINDOW).mean(),
    lnw=df['ln'].shift(-SHIFT + 1).rolling(window=WINDOW).mean(),
    cnw=df['cn'].shift(-SHIFT + 1).rolling(window=WINDOW).mean(),
    vnw=df['vn'].shift(-SHIFT + 1).rolling(window=WINDOW).mean(),
)
# df = df.assign(
#     onw=df['on'].ewm(span=WINDOW, adjust=False).mean(),
#     hnw=df['hn'].ewm(span=WINDOW, adjust=False).mean(),
#     lnw=df['ln'].ewm(span=WINDOW, adjust=False).mean(),
#     cnw=df['cn'].ewm(span=WINDOW, adjust=False).mean(),
#     vnw=df['vn'].ewm(span=WINDOW, adjust=False).mean(),
# )
df = df.assign(
    ohw=df['onw'] / df['hnw'],
    hlw=df['hnw'] / df['lnw'],
    ocw=df['onw'] / df['cnw'],
    lcw=df['lnw'] / df['cnw'],
    olw=df['onw'] / df['lnw'],
    hcw=df['hnw'] / df['cnw'],
)

df[['ot', 'ht', 'lt', 'ct']] = df[['on', 'hn', 'ln', 'cn']].shift(-SHIFT)
df.dropna(inplace=True)

A = df[['on', 'hn', 'ln', 'cn', 'vn', 'oh', 'hl', 'oc',
        'lc', 'ol', 'hc', 'onw', 'hnw', 'lnw', 'cnw', 'vnw', 'ohw', 'hlw',
        'ocw', 'lcw', 'olw', 'hcw']].values
T = df[['ot', 'ht', 'lt', 'ct']].values

# print(A.shape)
# print(T.shape)


model = Model.init_rng(
    22,
    [44, True, Fn.SIGM],
    [4, True, Fn.ReLU],
)

errors = model.train(A, T, lr=0.005, epochs=100_000, stop_at=0.0015, verbose=10, batch_size=1200)

plt.plot(errors)
plt.show()

# print(f'{model=}')
for i in range(20):
    print(f'{i} =======')
    ix = random.randint(0, len(A))
    r = model.activate(A[ix])
    print(f'{r=}')
    print(f'{T[ix]=}')
    print(f'{(r/T[ix]*100).astype(int)=}')

print(f'{model=}')
