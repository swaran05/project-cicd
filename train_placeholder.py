import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
import os
import pickle

ROOT = os.path.dirname(__file__)
MODEL_PATH = os.path.join(ROOT, "app", "model.h5")
SCALER_PATH = os.path.join(ROOT, "app", "scaler.pkl")

def make_dummy_data(n=1000):
    # Notebook hinted at 5 features: venue, batting_team, bowling_team, striker, bowler
    X = np.random.randint(0, 100, size=(n,5)).astype(float)
    # create a target loosely correlated with features
    y = (X.sum(axis=1) * 0.5 + np.random.randn(n)*10).astype(float)
    return X, y

def train_and_save():
    X, y = make_dummy_data(2000)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = keras.Sequential([
        keras.layers.Input(shape=(5,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dense(16, activation='relu'),
        keras.layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(Xs, y, epochs=5, batch_size=32, verbose=1)
    model.save(MODEL_PATH)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print("Saved model to", MODEL_PATH)
    print("Saved scaler to", SCALER_PATH)

if __name__ == '__main__':
    train_and_save()
