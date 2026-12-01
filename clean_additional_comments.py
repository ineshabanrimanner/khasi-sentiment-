import csv
import html
import re
import unicodedata
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "additional_comments_raw.csv"
OUTPUT_FILE = BASE_DIR / "additional_comments_cleaned.csv"
BASELINE_FILE = BASE_DIR / "khasi_sentiment_final2.xlsx"
TARGET_VALID_COMMENTS = 3000
MIN_LATIN_RATIO = 0.9

ALL_MARKERS = set(
    """nga ngi phi khasi khublei shet sngew shisha hynrei jong ka ki u ba ban bha
    dei lah noh ruh shuh kum kumno kane kito kiba kiar khlem ngam ngin pat pyni
    iing shnong soh doh ja jajew ktung rynsun ia tip re mo te suda shibun mynta
    ha em ym leh jaw dud neilieh neiiong kong pyn eh jan dap jing ibang bang khot
    bam lang teng sla aiu uto ngan palat rit bad bah ng ba la kumta kumne hikai
    pyrshang pynmih shna shong tang""".split()
)

STRONG = set(
    """nga ngi khublei shisha hynrei jong sngew kumno kito kiba khlem shnong
    mynta ym ia shibun kumta kumne ngan ngin ngam ruh shuh iing pyni hikai
    shong jing""".split()
)
WEAK = ALL_MARKERS - STRONG

SPAM_PATTERN = re.compile(
    r"https?://\S+|www\.\S+"
    r"|\b(?:earn(?:ing)?\s+(?:money|cash|income)|make\s+money|"
    r"investment|cryptocurrency|crypto|forex|binary\s+options|"
    r"casino|betting|giveaway|airdrop|free\s+(?:bitcoin|crypto))\b"
    r"|\b(?:subscribe\s+to\s+my\s+(?:youtube\s+)?channel|"
    r"(?:check|visit)\s+my\s+(?:youtube\s+)?channel|"
    r"follow\s+me\s+on\s+(?:instagram|facebook|tiktok)|"
    r"(?:whatsapp|telegram)\s+(?:me|at|number)|contact\s+me|dm\s+me)\b",
    re.IGNORECASE,
)

OUTPUT_FIELDNAMES = [
    "channel_name",
    "channel_id",
    "video_id",
    "video_title",
    "comment_id",
    "parent_comment_id",
    "is_reply",
    "comment_text",
    "romanized_comment_text",
    "published_at",
    "like_count",
    "manual_sentiment",
]


def normalize_text(text):
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return re.sub(r"\bng\b", "nga", text, flags=re.IGNORECASE).strip()


def clean_text(text):
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"@\w[\w.]*", " ", text)
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", text)
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def is_mostly_latin(text):
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return False
    latin = sum(1 for character in letters if character.isascii())
    return latin / len(letters) >= MIN_LATIN_RATIO


def looks_khasi(text):
    if not is_mostly_latin(text):
        return False
    words = set(re.findall(r"[a-z]+", text.casefold()))
    return len(words & STRONG) >= 1 or len(words & WEAK) >= 3


def text_key(text):
    normalized = re.sub(r"[^\w\s]", "", text.casefold())
    return re.sub(r"\s+", " ", normalized).strip()


def load_baseline_duplicates():
    if not BASELINE_FILE.exists():
        raise FileNotFoundError(
            f"Trusted duplicate-check file not found: {BASELINE_FILE}"
        )

    # Read only IDs and text. Sentiment columns are deliberately not loaded.
    baseline = pd.read_excel(
        BASELINE_FILE,
        usecols=["comment_id", "romanized_comment_text"],
    )
    ids = set()
    texts = set()
    for _, row in baseline.iterrows():
        comment_id = str(row["comment_id"]).strip()
        if comment_id and comment_id.casefold() != "nan":
            ids.add(comment_id)

        text = row["romanized_comment_text"]
        if pd.notna(text):
            key = text_key(clean_text(normalize_text(str(text))))
            if key:
                texts.add(key)
    return ids, texts


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE.name} not found. Run get_comments.py first."
        )

    baseline_ids, baseline_texts = load_baseline_duplicates()
    seen_ids = set(baseline_ids)
    seen_texts = set()
    kept_rows = []
    removed_blank = 0
    removed_spam = 0
    removed_not_khasi = 0
    removed_duplicate_id = 0
    removed_duplicate_text = 0

    with INPUT_FILE.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if not reader.fieldnames or "comment_text" not in reader.fieldnames:
            raise ValueError(
                f"{INPUT_FILE.name} must contain a comment_text column."
            )

        for row in reader:
            original_text = row.get("comment_text") or ""
            text = clean_text(normalize_text(original_text))
            if len(re.findall(r"[a-z]", text.casefold())) < 3:
                removed_blank += 1
                continue

            if (
                SPAM_PATTERN.search(original_text)
                or SPAM_PATTERN.search(text)
            ):
                removed_spam += 1
                continue

            if not looks_khasi(text):
                removed_not_khasi += 1
                continue

            comment_id = (row.get("comment_id") or "").strip()
            if comment_id and comment_id in seen_ids:
                removed_duplicate_id += 1
                continue

            normalized_text = text_key(text)
            if normalized_text in baseline_texts:
                removed_duplicate_text += 1
                continue

            video_id = (row.get("video_id") or "").strip()
            if len(normalized_text.split()) >= 4:
                duplicate_key = normalized_text
            else:
                duplicate_key = (video_id, normalized_text)
            if duplicate_key in seen_texts:
                removed_duplicate_text += 1
                continue

            if comment_id:
                seen_ids.add(comment_id)
            seen_texts.add(duplicate_key)
            row["romanized_comment_text"] = text
            row["manual_sentiment"] = ""
            kept_rows.append(row)

    with OUTPUT_FILE.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=OUTPUT_FIELDNAMES,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(kept_rows)

    print(f"Saved {len(kept_rows)} cleaned comments to: {OUTPUT_FILE}")
    print("The manual_sentiment column is blank; no sentiment was assigned.")
    print(f"Removed spam/promotional comments: {removed_spam}")
    print(f"Removed duplicate comment IDs: {removed_duplicate_id}")
    print(f"Removed duplicate comment texts: {removed_duplicate_text}")
    print(f"Removed blank/too-short comments: {removed_blank}")
    print(f"Removed non-Khasi/non-Roman comments: {removed_not_khasi}")
    if len(kept_rows) < TARGET_VALID_COMMENTS:
        print(
            f"Currently {len(kept_rows)} valid comments; "
            f"{TARGET_VALID_COMMENTS - len(kept_rows)} more are needed "
            "to reach 3,000. Add more video URLs and collect again."
        )
    else:
        print(f"Reached the target of {TARGET_VALID_COMMENTS} valid comments.")


if __name__ == "__main__":
    main()
