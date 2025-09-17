import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import pickle as pk

df = pd.read_csv('./db/datas/fashion-mnist_train.csv', sep=',')
df_test = pd.read_csv('./db/datas/fashion-mnist_test.csv', sep=',')

Y_train = df['label'].values
X_train = df.drop(columns='label', axis=1).values

Y_test = df_test['label'].values
X_test = df_test.drop(columns='label', axis=1).values

X_train = X_train.reshape(-1, 28, 28, 1).astype('float32')
X_test = X_test.reshape(-1, 28, 28, 1).astype('float32')

X_train = X_train / 255.0
X_test = X_test / 255.0

with open('./db/pre_processed/processed.pkl', mode='wb') as f:
    pk.dump([X_train, X_test, Y_train, Y_test], f)
