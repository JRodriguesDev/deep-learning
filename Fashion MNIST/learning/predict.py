import pickle as pk
import numpy as np

from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import load_model #type: ignore

with open('db/pre_processed/processed.pkl', mode='rb') as f:
    X_train, X_test, Y_train, Y_test = pk.load(f)

loaded_model = load_model('./db/models/neurals_network.keras')

prev = loaded_model.predict(X_test)

prev = np.argmax(prev, axis=1)

print(accuracy_score(Y_test, prev))
print(classification_report(Y_test, prev))

