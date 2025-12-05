import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Import library Machine Learning
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# Import library NLP (FastText)
from gensim.models import FastText
from gensim.utils import simple_preprocess

# ======================================================
# 1. Load Dataset
# ======================================================
file_path = "combined_data.csv"

if not os.path.exists(file_path):
    print(f"❌ ERROR: File '{file_path}' tidak ditemukan!")
    print("👉 Silakan upload file 'combined_data.csv' ke menu Files di sebelah kiri.")
else:
    print(f"✅ File ditemukan: {file_path}")
    df = pd.read_csv(file_path)

    # Bersihkan data
    df = df[['label', 'text']].dropna()
    df["label"] = df["label"].astype(int)

    X = df["text"]
    y = df["label"]

    print("Jumlah data:", len(df))
    print("Distribusi label:")
    print(y.value_counts())

    # ======================================================
    # 2. Train-Test Split
    # ======================================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ======================================================
    # 3. Training FastText
    # ======================================================
    print("\nTraining FastText Model... (Mohon tunggu sebentar)")
    sentences = [simple_preprocess(str(text)) for text in X_train]

    # Latih model FastText
    ft_model = FastText(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=2,
        workers=4,
        sg=1  # skip-gram
    )

    print("✅ FastText trained. Vector Size:", ft_model.wv.vector_size)

    # ======================================================
    # 4. Custom Vectorizer (PERBAIKAN STRUKTUR CLASS)
    # ======================================================
    class FastTextVectorizer(BaseEstimator, TransformerMixin):
        def __init__(self, ft_model=None):
            # PENTING: Nama self.variabel harus sama persis dengan nama parameter
            self.ft_model = ft_model
            if ft_model:
                self.vector_size = ft_model.wv.vector_size
            else:
                self.vector_size = 100

        def fit(self, X, y=None):
            return self

        def transform(self, X):
            vectors = []
            for text in X:
                tokens = simple_preprocess(str(text))
                
                if self.ft_model:
                    # Ambil vektor kata jika ada dalam model
                    word_vecs = [self.ft_model.wv[w] for w in tokens if w in self.ft_model.wv]
                    
                    if len(word_vecs) > 0:
                        vectors.append(np.mean(word_vecs, axis=0))
                    else:
                        vectors.append(np.zeros(self.vector_size))
                else:
                    vectors.append(np.zeros(self.vector_size))
            
            return np.array(vectors)

    # ======================================================
    # 5. Daftar Model & Persiapan Folder
    # ======================================================
    models = {
        "Gaussian NB": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM": LinearSVC(random_state=42, dual='auto'),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }

    results = []
    
    # Folder penyimpanan
    save_folder = "."
    cm_ft_folder = os.path.join(save_folder, "cm_fasttext")
    os.makedirs(cm_ft_folder, exist_ok=True)
    
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    # ======================================================
    # 6. Loop Evaluasi Model
    # ======================================================
    for model_name, clf in models.items():
        print(f"\n==================== {model_name} (FastText) ====================")

        pipe = Pipeline([
            ("ft", FastTextVectorizer(ft_model=ft_model)),
            ("clf", clf)
        ])

        # Train & Predict
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # Hitung Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

        # Tampilkan Hasil Utama
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Ham (0)", "Spam (1)"],
            yticklabels=["Ham (0)", "Spam (1)"]
        )
        plt.title(f"Confusion Matrix (FastText + {model_name})")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")

        # Simpan & Tampilkan Gambar CM
        slug = model_name.lower().replace(" ", "_")
        cm_file = os.path.join(cm_ft_folder, f"cm_fasttext_{slug}.png")
        plt.savefig(cm_file, dpi=300, bbox_inches="tight")
        print(f"Gambar CM tersimpan di: {cm_file}")
        
        plt.show()
        plt.close()

        # Hitung Cross Validation
        # (Ini mungkin memakan waktu agak lama, harap bersabar)
        cv_scores = cross_val_score(pipe, X, y, cv=kfold, scoring="accuracy")
        
        # Tampilkan Hasil CV
        print(f"CV Accuracies: {cv_scores}")
        print(f"Mean CV Acc  : {cv_scores.mean():.4f}")
        print(f"Std CV Acc   : {cv_scores.std():.4f}")

        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "Mean CV Acc": cv_scores.mean(),
            "Std CV": cv_scores.std(),
        })

    # ======================================================
    # 7. Tabel Hasil Akhir
    # ======================================================
    results_df = pd.DataFrame(results)
    
    # Sorting biar rapi
    order = ["Gaussian NB", "Random Forest", "SVM", "Logistic Regression", "Decision Tree"]
    results_df["order"] = results_df["Model"].apply(lambda x: order.index(x) if x in order else 99)
    results_df = results_df.sort_values("order").drop(columns="order")

    print("\n\n=== HASIL PERBANDINGAN MODEL (FastText) ===")
    print(results_df.to_string(index=False))

    # Grafik Perbandingan
    plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["Mean CV Acc"], color="green")
    plt.ylim(0, 1.1)
    plt.ylabel("Mean CV Accuracy")
    plt.title("Perbandingan Mean CV Accuracy (FastText)")
    plt.xticks(rotation=30, ha="right")

    # Simpan & Tampilkan Grafik
    plot_path = os.path.join(save_folder, "mean_cv_accuracy_fasttext_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    print(f"\nGrafik Perbandingan tersimpan di: {plot_path}")
    
    plt.show()
    plt.close()