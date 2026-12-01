
import csv
import re
import unicodedata
from pathlib import Path

# Find the folder containing this Python file
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "raw_comments.csv"
OUTPUT_FILE = BASE_DIR / "romanized_comments.csv"

# Add only short forms whose meanings you have verified
SHORT_FORMS = {
    "ng": "nga",
}

def normalize_text(text):
    if not text:
        return ""

    # Normalize Unicode without deleting emojis
    text = unicodedata.normalize("NFC", text)

    # Standardize quotation marks
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')

    # Expand verified short forms as whole words
    for short_form, full_form in SHORT_FORMS.items():
        pattern = r"\b" + re.escape(short_form) + r"\b"
        text = re.sub(pattern, full_form, text, flags=re.IGNORECASE)

    return text.strip()


# Read the original CSV
with INPUT_FILE.open(
    "r", encoding="utf-8-sig", newline=""
) as input_file:

    reader = csv.DictReader(input_file)

    if not reader.fieldnames or "comment_text" not in reader.fieldnames:
        raise ValueError(
            "raw_comments.csv must contain a comment_text column"
        )

    fieldnames = list(reader.fieldnames)
    rows = list(reader)

# Add a separate processed-text column
if "romanized_comment_text" not in fieldnames:
    fieldnames.insert(
        fieldnames.index("comment_text") + 1,
        "romanized_comment_text"
    )

# Save the processed CSV
with OUTPUT_FILE.open(
    "w", encoding="utf-8-sig", newline=""
) as output_file:

    writer = csv.DictWriter(output_file, fieldnames=fieldnames)
    writer.writeheader()

    for row in rows:
        row["romanized_comment_text"] = normalize_text(
            row.get("comment_text")
        )
        writer.writerow(row)

print(f"Processed {len(rows)} comments.")
print(f"Saved CSV to: {OUTPUT_FILE}")
