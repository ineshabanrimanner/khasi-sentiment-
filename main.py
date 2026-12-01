"""Beginner-friendly comparison of Khasi sentiment machine-learning models."""

import json
import re
import random
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Conv1D,
    Dense,
    Dropout,
    Embedding,
    GlobalMaxPooling1D,
    Input,
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


PROJECT_FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = PROJECT_FOLDER / "results_keras"
MODEL_FOLDER = PROJECT_FOLDER / "trained_models_keras"
TEXT_COLUMN = "romanized_comment_text"
LABEL_COLUMN = "sentiment"
LABELS = ["negative", "neutral", "positive"]
RANDOM_STATE = 42
MAX_WORDS = 20000
MAX_SEQUENCE_LENGTH = 100
EPOCHS = 10
BATCH_SIZE = 64

matplotlib.use("Agg")


def find_excel_file():
    """Prefer the balanced labeled workbook, then fall back to older workbooks."""
    expanded_balanced_file = PROJECT_FOLDER / "khasi_sentiment_balanced_10001.xlsx"
    balanced_file = PROJECT_FOLDER / "khasi_sentiment_balanced_10000.xlsx"
    merged_file = PROJECT_FOLDER / "khasi_sentiment_merged.xlsx"
    requested_file = PROJECT_FOLDER / "khasi_sentiment_final.xlsx"
    available_file = PROJECT_FOLDER / "khasi_sentiment_final2.xlsx"

    if expanded_balanced_file.exists():
        return expanded_balanced_file
    if balanced_file.exists():
        return balanced_file
    if merged_file.exists():
        return merged_file
    if requested_file.exists():
        return requested_file
    if available_file.exists():
        print(
            "Note: khasi_sentiment_merged.xlsx and "
            "khasi_sentiment_final.xlsx were not found. "
            "Using khasi_sentiment_final2.xlsx."
        )
        return available_file

    raise FileNotFoundError(
        "Put khasi_sentiment_balanced_10001.xlsx, "
        "khasi_sentiment_balanced_10000.xlsx, khasi_sentiment_merged.xlsx, "
        "khasi_sentiment_final.xlsx, or khasi_sentiment_final2.xlsx beside main.py."
    )


def clean_dataset():
    """Read the real workbook, normalize labels, and handle duplicates."""
    excel_file = find_excel_file()
    data = pd.read_excel(excel_file, keep_default_na=False)
    required_columns = [TEXT_COLUMN, LABEL_COLUMN]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing required column(s) in the Excel file: "
            + ", ".join(missing_columns)
        )

    print(f"Reading dataset: {excel_file.name}")
    print(f"Rows in original workbook: {len(data)}")

    data[TEXT_COLUMN] = data[TEXT_COLUMN].fillna("").astype(str).str.strip()
    data[LABEL_COLUMN] = (
        data[LABEL_COLUMN].fillna("").astype(str).str.strip().str.lower()
    )

    # Correct known spelling variants after trimming leading/trailing spaces.
    data[LABEL_COLUMN] = data[LABEL_COLUMN].replace(
        {"meutral": "neutral"}
    )

    blank_rows = data[
        data[TEXT_COLUMN].eq("") | data[LABEL_COLUMN].eq("")
    ]
    if len(blank_rows) > 0:
        print(f"Rows removed because text or label was blank: {len(blank_rows)}")
        data = data.drop(blank_rows.index)

    unsupported_labels = sorted(set(data[LABEL_COLUMN]) - set(LABELS))
    if unsupported_labels:
        print(f"Rows with unsupported labels will be removed: {unsupported_labels}")
        data = data[data[LABEL_COLUMN].isin(LABELS)].copy()

    # This key is only used to find repeated comments. The original comment
    # text, including Romanized Khasi words and emojis, remains unchanged.
    data["_duplicate_key"] = data[TEXT_COLUMN].map(
        lambda value: re.sub(r"\s+", " ", value.casefold()).strip()
    )
    label_counts = data.groupby("_duplicate_key")[LABEL_COLUMN].nunique()
    conflicting_keys = label_counts[label_counts > 1].index
    if len(conflicting_keys) > 0:
        conflict_rows = data["_duplicate_key"].isin(conflicting_keys)
        print(
            f"Conflicting duplicate comments removed: "
            f"{int(conflict_rows.sum())} rows in {len(conflicting_keys)} groups"
        )
        data = data[~conflict_rows].copy()

    before_duplicates = len(data)
    data = data.drop_duplicates(subset="_duplicate_key", keep="first").copy()
    removed_duplicates = before_duplicates - len(data)
    print(f"Repeated comments removed: {removed_duplicates}")

    data = data.drop(columns=["_duplicate_key"]).reset_index(drop=True)
    if data.empty:
        raise ValueError("No rows remain after cleaning the workbook.")
    if set(data[LABEL_COLUMN]) != set(LABELS):
        raise ValueError(
            "All three labels (negative, neutral, positive) must remain "
            "after cleaning."
        )

    print(f"Rows used for modeling: {len(data)}")
    print("Label counts after cleaning:")
    print(data[LABEL_COLUMN].value_counts().reindex(LABELS).to_string())
    return data


def get_class_weights(labels):
    """Give smaller classes more importance during training."""
    classes = np.array(LABELS)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=np.asarray(labels),
    )
    return dict(zip(classes, weights))


def create_ml_models(class_weights):
    """Return all requested traditional machine-learning models."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight=class_weights,
            random_state=RANDOM_STATE,
        ),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5, fit_prior=False),
        "SVM": LinearSVC(
            class_weight=class_weights,
            max_iter=10000,
            random_state=RANDOM_STATE,
        ),
    }


def make_neural_model(architecture, vocabulary_size, number_of_labels):
    """Build a convolutional neural network for sentiment classification."""
    if architecture != "CNN":
        raise ValueError(f"Unsupported neural architecture: {architecture}")

    model = Sequential()
    model.add(Input(shape=(MAX_SEQUENCE_LENGTH,)))
    model.add(Embedding(vocabulary_size, 64, mask_zero=True))
    model.add(Conv1D(128, kernel_size=5, activation="relu"))
    model.add(GlobalMaxPooling1D())
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dropout(0.3))
    model.add(Dense(number_of_labels, activation="softmax"))
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def measure_model(model_name, actual_labels, predicted_labels):
    """Calculate the requested test metrics and print a class report."""
    accuracy = accuracy_score(actual_labels, predicted_labels)
    precision = precision_score(
        actual_labels, predicted_labels, average="macro", zero_division=0
    )
    recall = recall_score(
        actual_labels, predicted_labels, average="macro", zero_division=0
    )
    f1 = f1_score(
        actual_labels, predicted_labels, average="macro", zero_division=0
    )

    print(f"\n{model_name} classification report:")
    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
    )
    print(report)
    return {
        "model": model_name,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }, report


def save_confusion_matrix(model_name, actual_labels, predicted_labels):
    """Save a confusion matrix as a CSV file and an image."""
    safe_name = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    matrix = confusion_matrix(actual_labels, predicted_labels, labels=LABELS)
    matrix_folder = RESULTS_FOLDER / "confusion_matrices"
    matrix_folder.mkdir(parents=True, exist_ok=True)

    matrix_frame = pd.DataFrame(matrix, index=LABELS, columns=LABELS)
    matrix_frame.index.name = "actual"
    matrix_frame.to_csv(matrix_folder / f"{safe_name}.csv")

    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        title=f"{model_name} confusion matrix",
        xlabel="Predicted label",
        ylabel="Actual label",
        xticks=range(len(LABELS)),
        yticks=range(len(LABELS)),
        xticklabels=LABELS,
        yticklabels=LABELS,
    )
    axis.tick_params(axis="x", labelrotation=25)
    for row in range(len(LABELS)):
        for column in range(len(LABELS)):
            axis.text(column, row, matrix[row, column], ha="center", va="center")
    figure.tight_layout()
    figure.savefig(matrix_folder / f"{safe_name}.png", dpi=150)
    plt.close(figure)
    return matrix


def save_comparison_graphs(metrics):
    """Save separate accuracy and macro-F1 comparison graphs."""
    for metric_name, graph_title in [
        ("accuracy", "Accuracy comparison"),
        ("f1_macro", "Macro F1-score comparison"),
    ]:
        ordered = metrics.sort_values(metric_name, ascending=False)
        figure, axis = plt.subplots(figsize=(12, 6))
        axis.bar(ordered["model"], ordered[metric_name], color="steelblue")
        axis.set_title(graph_title)
        axis.set_ylabel("Score")
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", labelrotation=40)
        figure.tight_layout()
        figure.savefig(RESULTS_FOLDER / f"{metric_name}_comparison.png", dpi=160)
        plt.close(figure)


def main():
    """Train and evaluate every model with one shared 80/20 test set."""
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)

    data = clean_dataset()
    comments = data[TEXT_COLUMN].tolist()
    labels = data[LABEL_COLUMN].tolist()

    # Duplicate comments were grouped and removed before splitting. Stratifying
    # keeps the class proportions similar in training and testing.
    train_text, test_text, train_labels, test_labels = train_test_split(
        comments,
        labels,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    print(f"\nTraining rows: {len(train_text)}")
    print(f"Testing rows: {len(test_text)}")
    print("The same test rows are used for every model.")

    class_weights = get_class_weights(train_labels)
    print(f"Training class weights: {class_weights}")

    # TF-IDF is fitted only on training comments to avoid test-data leakage.
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        max_features=40000,
        sublinear_tf=True,
    )
    train_tfidf = vectorizer.fit_transform(train_text)
    test_tfidf = vectorizer.transform(test_text)
    joblib.dump(vectorizer, MODEL_FOLDER / "tfidf_vectorizer.joblib")
    print(f"TF-IDF features: {train_tfidf.shape[1]}")

    results = []
    reports = []
    test_predictions = pd.DataFrame(
        {"comment_text": test_text, "actual_sentiment": test_labels}
    )
    confusion_matrices = {}

    ml_models = create_ml_models(class_weights)
    for model_name, model in ml_models.items():
        print(f"\nTraining {model_name}...")
        model.fit(train_tfidf, train_labels)
        predictions = model.predict(test_tfidf)
        joblib.dump(model, MODEL_FOLDER / f"{model_name.lower().replace(' ', '_')}.joblib")

        model_result, report = measure_model(
            model_name, test_labels, predictions
        )
        results.append(model_result)
        reports.append(f"{model_name}\n{report}")
        confusion_matrices[model_name] = save_confusion_matrix(
            model_name, test_labels, predictions
        )
        test_predictions[
            "predicted_" + model_name.lower().replace(" ", "_")
        ] = predictions

    # Fit the Keras tokenizer only on training comments. Empty filters preserve
    # punctuation and emoji tokens along with Romanized Khasi words.
    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>",
        filters="",
        lower=True,
    )
    tokenizer.fit_on_texts(train_text)
    train_sequences = tokenizer.texts_to_sequences(train_text)
    test_sequences = tokenizer.texts_to_sequences(test_text)
    train_padded = pad_sequences(
        train_sequences,
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post",
    )
    test_padded = pad_sequences(
        test_sequences,
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="post",
        truncating="post",
    )
    label_to_number = {label: number for number, label in enumerate(LABELS)}
    train_numbers = np.array([label_to_number[label] for label in train_labels])
    number_to_label = {number: label for label, number in label_to_number.items()}
    neural_class_weights = {
        label_to_number[label]: weight for label, weight in class_weights.items()
    }
    with open(MODEL_FOLDER / "tokenizer.json", "w", encoding="utf-8") as file:
        file.write(tokenizer.to_json())
    with open(MODEL_FOLDER / "label_mapping.json", "w", encoding="utf-8") as file:
        json.dump(label_to_number, file, indent=2)

    vocabulary_size = min(MAX_WORDS, len(tokenizer.word_index) + 1)
    for model_name in ["CNN"]:
        print(f"\nTraining {model_name}...")
        model = make_neural_model(model_name, vocabulary_size, len(LABELS))
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=2,
            restore_best_weights=True,
        )
        model.fit(
            train_padded,
            train_numbers,
            validation_split=0.10,
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=neural_class_weights,
            callbacks=[early_stopping],
            verbose=1,
        )
        predicted_numbers = model.predict(test_padded, verbose=0).argmax(axis=1)
        predictions = [number_to_label[number] for number in predicted_numbers]
        model.save(MODEL_FOLDER / f"{model_name.lower()}.keras")

        model_result, report = measure_model(model_name, test_labels, predictions)
        results.append(model_result)
        reports.append(f"{model_name}\n{report}")
        confusion_matrices[model_name] = save_confusion_matrix(
            model_name, test_labels, predictions
        )
        test_predictions[f"predicted_{model_name.lower()}"] = predictions

    results_frame = pd.DataFrame(results).sort_values(
        "f1_macro", ascending=False
    )
    results_frame.to_csv(RESULTS_FOLDER / "model_comparison.csv", index=False)
    test_predictions.to_csv(
        RESULTS_FOLDER / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with open(
        RESULTS_FOLDER / "classification_reports.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write("\n\n".join(reports))

    # Save all confusion matrices together for a quick visual comparison.
    column_count = 4
    row_count = int(np.ceil(len(confusion_matrices) / column_count))
    figure, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(16, 4 * row_count),
        squeeze=False,
    )
    for axis, (model_name, matrix) in zip(axes.flat, confusion_matrices.items()):
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(model_name)
        axis.set_xticks(range(len(LABELS)), LABELS, rotation=35)
        axis.set_yticks(range(len(LABELS)), LABELS)
        for row in range(len(LABELS)):
            for column in range(len(LABELS)):
                axis.text(column, row, matrix[row, column], ha="center", va="center")
    for axis in axes.flat[len(confusion_matrices):]:
        axis.set_visible(False)
    figure.suptitle("Confusion matrices (rows: actual, columns: predicted)")
    figure.tight_layout()
    figure.savefig(RESULTS_FOLDER / "all_confusion_matrices.png", dpi=160)
    plt.close(figure)

    save_comparison_graphs(results_frame)

    print("\nFinal comparison (macro precision, recall and F1):")
    print(results_frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResults saved in: {RESULTS_FOLDER}")
    print(f"Models saved separately in: {MODEL_FOLDER}")


if __name__ == "__main__":
    main()
