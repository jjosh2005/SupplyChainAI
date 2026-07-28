!pip -q install tensorflow scikit-learn pandas matplotlib

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from google.colab import files

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

tf.random.set_seed(42)

DATA_PATH = None

if DATA_PATH is None:
    uploaded = files.upload()
    DATA_PATH = next(iter(uploaded))

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded")
print(df.head())
print("\nShape:", df.shape)

TARGET_COLUMN = "Late_delivery_risk"

df = df.drop_duplicates()

empty_cols = [c for c in df.columns if df[c].isna().all()]
if empty_cols:
    print("\nDropping fully-empty columns:", empty_cols)
    df = df.drop(columns=empty_cols)

for col in df.select_dtypes(include=np.number):
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object"):
    df[col] = df[col].fillna(df[col].mode()[0])

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

if y.dtype == "object":
    y = pd.factorize(y)[0]

X = pd.get_dummies(X)

print("\nEncoded feature shape:", X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(256, activation='relu'),
    Dropout(0.3),

    Dense(128, activation='relu'),
    Dropout(0.3),

    Dense(64, activation='relu'),

    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

early_stop = EarlyStopping(
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=64,
    callbacks=[early_stop],
    verbose=1
)

loss, accuracy = model.evaluate(X_test, y_test)

print("\nTest Accuracy:", accuracy)

predictions = (model.predict(X_test) > 0.5).astype(int)

print("\nClassification Report")
print(classification_report(y_test, predictions))

model.save("supply_chain_model.keras")

print("\nModel saved as supply_chain_model.keras")

plt.figure(figsize=(10,5))

plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.legend()
plt.title("Accuracy")
plt.show()

plt.figure(figsize=(10,5))

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.legend()
plt.title("Loss")
plt.show()
