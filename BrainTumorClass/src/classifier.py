from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os
import numpy as np

def train_svm(features_train, features_test, y_train, y_test):

    print("\nApplying PCA...")
    pca = PCA(n_components=50)
    features_train_pca = pca.fit_transform(features_train)
    features_test_pca = pca.transform(features_test)

    print("Training Advanced RBF SVM...")
    svm = SVC(kernel='rbf', C=300, gamma=0.01, probability=True)
    svm.fit(features_train_pca, y_train)

    predictions = svm.predict(features_test_pca)

    acc = accuracy_score(y_test, predictions)

    print("\nFinal Accuracy:", acc)
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    # 🔥 Create models folder if not exists
    os.makedirs("models", exist_ok=True)

    # 🔥 Save models
    joblib.dump(svm, "models/svm_model.pkl")
    joblib.dump(pca, "models/pca_model.pkl")

    print("\nModels saved successfully in models/ folder!")

    return acc


def baseline_linear_svm(features_train, features_test, y_train, y_test):
    print("Training Linear SVM...")
    svm = SVC(kernel='linear')
    svm.fit(features_train, y_train)
    predictions = svm.predict(features_test)
    acc = accuracy_score(y_test, predictions)
    print("\nBaseline Linear SVM Accuracy:", acc)
    print("\nClassification Report (Linear SVM):\n")
    print(classification_report(y_test, predictions))
    return acc

def model2_decision_tree(features_train, features_test, y_train, y_test):
    print("Training Decision Tree...")
    dt = DecisionTreeClassifier(max_depth=2, random_state=42)
    dt.fit(features_train, y_train)
    predictions = dt.predict(features_test)
    acc = accuracy_score(y_test, predictions)
    print("\nModel 2 (Decision Tree) Accuracy:", acc)
    print("\nClassification Report (Decision Tree):\n")
    print(classification_report(y_test, predictions))
    return acc

def model3_knn(features_train, features_test, y_train, y_test):
    print("Training KNN...")
    knn = KNeighborsClassifier(n_neighbors=50)
    knn.fit(features_train, y_train)
    predictions = knn.predict(features_test)
    acc = accuracy_score(y_test, predictions)
    print("\nModel 3 (KNN) Accuracy:", acc)
    print("\nClassification Report (KNN):\n")
    print(classification_report(y_test, predictions))
    return acc

def model4_cnn(X_train, X_test, y_train, y_test):
    """Lightweight CNN classifier trained directly on image data."""
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
    from tensorflow.keras.utils import to_categorical

    num_classes = len(np.unique(y_train))
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    img_h, img_w = X_train.shape[1], X_train.shape[2]
    channels = 1 if len(X_train.shape) == 3 else X_train.shape[3]

    if len(X_train.shape) == 3:
        X_train = X_train.reshape(-1, img_h, img_w, 1)
        X_test = X_test.reshape(-1, img_h, img_w, 1)

    # Intentionally lightweight architecture
    model = Sequential([
        Input(shape=(img_h, img_w, channels)),
        Conv2D(16, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # Train for few epochs — intentionally limited
    model.fit(X_train, y_train_cat,
              epochs=5,
              batch_size=32,
              validation_split=0.1,
              verbose=1)

    _, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\nModel 4 (CNN) Accuracy: {acc}")
    return acc