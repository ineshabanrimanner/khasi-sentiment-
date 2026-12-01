# Sentiment Analysis of Romanized Khasi YouTube Comments

A beginner-friendly Python project that compares six classical machine-learning
algorithms and three TensorFlow/Keras neural models using the labeled
comments already in the Excel workbook. No fake comments or labels are made.
The source workbook is only read and is never overwritten.

## Dataset inspection

`main.py` prefers `khasi_sentiment_balanced_10001.xlsx`, then falls back to
`khasi_sentiment_balanced_10000.xlsx`, `khasi_sentiment_merged.xlsx`,
`khasi_sentiment_final.xlsx`, and `khasi_sentiment_final2.xlsx`.

The expanded balanced workbook was created from the merged workbook after
cleaning and deduplication. It has 10,001 labeled rows: 3,199 negative, 3,401
neutral, and 3,401 positive. All available negative examples were retained;
the first 3,401 cleaned comments in each other class were selected in workbook
order. The original source workbook was not modified.

The balanced workbook has these fields:

- Comment text: `romanized_comment_text`
- Sentiment label: `sentiment`

The source merged workbook contained 3,201 negative, 7,697 neutral, and 4,219
positive labels before cleaning and duplicate handling.
Labels are trimmed and converted to lowercase. The misspelling `meutral` is
changed to `neutral`. Empty text/labels and unsupported labels are excluded.
Repeated comments with the same normalized text and label are counted once.
If the same normalized comment has conflicting labels, that whole comment
group is excluded instead of guessing its correct label. Duplicate detection
does not modify the comment text used by the models; Romanized Khasi text and
emojis are preserved.

## Step-by-step setup (Windows)

Use Python 3.10, 3.11, or 3.12. Open PowerShell in this project folder.

1. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

2. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If activation is blocked, use `.\.venv\Scripts\python.exe` instead of
   `python` in the commands below.

3. Install libraries:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   TensorFlow installation is large and may take a few minutes. The Windows
   requirement installs the CPU-compatible `tensorflow-intel` package.

4. Run all ten models:

   ```powershell
   python main.py
   ```

   The Excel file must be beside `main.py`. The first run can take several
   minutes on a CPU.

5. Launch the error-analysis interface:

   ```powershell
   python -m streamlit run error_analysis_app.py
   ```

   The dashboard reads the latest files in `results_keras/`. Select a model to
   see its confusion matrix, per-class scores, and individual incorrect
   predictions. Filter errors by actual or predicted sentiment, search the
   comment text, and download the filtered rows as CSV. Run `main.py` first so
   the evaluation files are available.

## Collecting additional YouTube comments

`get_comments.py` keeps its original channel-handle mode. It now defaults to
the video-URL mode, using the individual video URLs listed in `VIDEO_URLS`.
Add more video URLs to that list before running:

```powershell
python get_comments.py
python clean_additional_comments.py
```

Video-mode downloads are saved separately in `additional_comments_raw.csv`.
The cleaner writes `additional_comments_cleaned.csv` and checks duplicates
only against `comment_id` and `romanized_comment_text` in the manually
verified `khasi_sentiment_final2.xlsx`. It does not read or use sentiment
labels from that workbook. Existing datasets and older CSV outputs are not
used as output destinations.

The additional cleaner applies the existing Romanized Khasi marker, Latin
script, spam, blank, and duplicate filters. It preserves the original
`comment_text`, leaves `manual_sentiment` blank, and does not infer sentiment.
Khasi/English classification is based on the project's existing word-marker
heuristics and should still be checked manually. The crawler can only collect
public comments available through the YouTube API; API quota, disabled
comments, and the comments on the selected videos may keep the total below
3,000. Add more URLs and rerun to append new comment IDs to the raw file.

## What `main.py` does

1. Reads the Excel workbook with `pandas.read_excel()`.
2. Cleans blank rows and label spelling/spacing, and safely removes duplicates.
3. Splits the cleaned real comments into an **80% training set and 20% test set**.
   The split is stratified so the three sentiment classes are represented in
   similar proportions. Duplicate comments are removed before the split to
   prevent the same comment appearing on both sides.
4. Fits a character n-gram TF-IDF vectorizer on training comments only.
5. Trains Logistic Regression, Multinomial Naive Bayes, SVM, Decision Tree,
   Random Forest, and KNN. SGD and Gradient Boosting are not included.
6. Uses the same held-out test comments to evaluate each model. Class weights
   are used for estimators that support them; Naive Bayes uses balanced class
   priors, and KNN uses distance weighting.
7. Fits a Keras Tokenizer and pads sequences for an average-embedding ANN,
   an LSTM, a bidirectional LSTM (BiLSTM), and a vanilla RNN. The tokenizer
   keeps punctuation and emoji tokens. All four neural models use class weights
   and early stopping on a validation portion of the training data. BERT is not
   part of this CPU training run.
8. Calculates accuracy, macro precision, macro recall, and macro F1, prints
   per-class classification reports, and saves comparison graphs and confusion
   matrices.

## Output folders

- `results_keras/model_comparison.csv` — accuracy, macro precision, macro
  recall, and macro F1 for all nine models.
- `results_keras/classification_reports.txt` — detailed classification report
  for every model.
- `results_keras/accuracy_comparison.png` and
  `results_keras/f1_macro_comparison.png` — model comparison graphs.
- `results_keras/confusion_matrices/` — each model's confusion matrix in CSV
  and PNG format.
- `results_keras/all_confusion_matrices.png` — all ten matrices in one
  image. Rows are actual labels; columns are predictions.
- `results_keras/test_predictions.csv` — actual test labels and every model's
  predictions.
- `trained_models_keras/` — six separate scikit-learn `.joblib` models, four
  `.keras` neural models, the TF-IDF vectorizer, tokenizer, and label mapping.

Generated files are kept separate from the Excel input. Rerunning `main.py`
updates these generated output folders only.

## Interpreting the metrics

The workbook contains more neutral than negative examples, so accuracy alone
can hide weak performance on a smaller class. Compare macro precision, recall,
and F1 along with each classification report and confusion matrix. The scores
measure agreement with the workbook's existing labels; they do not prove that
the original sentiment labels are correct.

TensorFlow runs on CPU on this Windows setup; no CUDA-capable NVIDIA GPU was
detected. This affects deep-learning training speed, not whether the models can
run.
