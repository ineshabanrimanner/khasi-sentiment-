import csv
import html
import re
from collections import Counter, defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "romanized_comments.csv"
OUTPUT_FILES = (
    BASE_DIR / "khasi_romanized_comments.csv",
    BASE_DIR / "khasi_romanized_comments_labeled.csv",
)
MAX_COMMENTS = 10_500
MIN_COMMENTS = 10_000

ALL_MARKERS = set(
    """nga ngi phi khasi khublei shet sngew shisha hynrei jong ka ki u ba ban bha
    dei lah noh ruh shuh kum kumno kane kito kiba kiar khlem ngam ngin pat pyni
    iing shnong soh doh ja jajew ktung rynsun ia tip re mo te suda shibun mynta
    ha em ym leh jaw dud neilieh neiiong kong pyn eh jan dap jing ibang bang khot
    bam lang teng sla aiu uto ngan palat rit bad bah ng ba la kumta kumne hikai
    pyrshang pynmih shna shong tang""".split()
)

# Words that are very unlikely to appear in English/Hindi/other text.
# Please review this list with your own Khasi knowledge.
STRONG = set(
    """nga ngi khublei shisha hynrei jong sngew kumno kito kiba khlem shnong
    mynta ym ia shibun kumta kumne ngan ngin ngam ruh shuh iing pyni hikai
    shong jing""".split()
)
# Ambiguous words (also common in English/texting). Need several to count.
WEAK = ALL_MARKERS - STRONG

MIN_LATIN_RATIO = 0.9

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


def is_mostly_latin(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if c.isascii())
    return latin / len(letters) >= MIN_LATIN_RATIO


def looks_khasi(text):
    if not is_mostly_latin(text):
        return False
    words = set(re.findall(r"[a-z]+", text.casefold()))
    return len(words & STRONG) >= 1 or len(words & WEAK) >= 3


def clean_text(text):
    text = html.unescape(text)                                   # &amp; &#39; etc.
    text = re.sub(r"<[^>]+>", " ", text)                         # HTML tags
    text = re.sub(r"@\w[\w.]*", " ", text)                       # @mentions
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " ", text)    # timestamps like 3:45
    text = re.sub(r"(.)\1{3,}", r"\1\1", text)                   # soooooo -> soo
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def allocate_quotas(channel_rows, target):
    quotas = {channel: 1 for channel in channel_rows}
    remaining = target - len(quotas)
    capacities = {
        channel: len(rows) - 1 for channel, rows in channel_rows.items()
    }
    total_capacity = sum(capacities.values())

    if remaining >= total_capacity:
        return {channel: len(rows) for channel, rows in channel_rows.items()}

    remainders = {}
    for channel, capacity in capacities.items():
        allocation, remainder = divmod(remaining * capacity, total_capacity)
        quotas[channel] += allocation
        remainders[channel] = remainder

    unallocated = target - sum(quotas.values())
    for channel in sorted(
        channel_rows,
        key=lambda name: (-remainders[name], name.casefold()),
    ):
        if unallocated == 0:
            break
        if quotas[channel] < len(channel_rows[channel]):
            quotas[channel] += 1
            unallocated -= 1

    return quotas


channel_rows = defaultdict(list)
seen_ids = set()
seen_texts = set()
removed_blank = 0
removed_duplicate_id = 0
removed_duplicate_text = 0
removed_not_khasi = 0
removed_spam = 0
expected_channels = set()

with INPUT_FILE.open("r", encoding="utf-8-sig", newline="") as input_file:
    reader = csv.DictReader(input_file)
    if not reader.fieldnames or "romanized_comment_text" not in reader.fieldnames:
        raise ValueError(
            "romanized_comments.csv must contain a romanized_comment_text column"
        )

    fieldnames = list(reader.fieldnames)
    for column in ("spam", "review_label"):
        if column not in fieldnames:
            fieldnames.append(column)

    for row_index, row in enumerate(reader):
        channel = (row.get("channel_name") or "").strip()
        if channel:
            expected_channels.add(channel)

        text = clean_text(row.get("romanized_comment_text") or "")
        row["romanized_comment_text"] = text
        if len(re.findall(r"[a-z]", text.casefold())) < 3:
            removed_blank += 1
            continue

        if SPAM_PATTERN.search(row.get("comment_text") or "") or SPAM_PATTERN.search(text):
            removed_spam += 1
            continue

        if not looks_khasi(text):
            removed_not_khasi += 1
            continue

        comment_id = (row.get("comment_id") or "").strip()
        if comment_id and comment_id in seen_ids:
            removed_duplicate_id += 1
            continue

        normalized_text = re.sub(r"[^\w\s]", "", text.casefold())
        normalized_text = re.sub(r"\s+", " ", normalized_text).strip()
        if len(normalized_text.split()) >= 4:
            # longer comments: duplicate anywhere in the dataset is removed
            text_key = normalized_text
        else:
            # short comments (e.g. "khublei bah"): only duplicates within a video
            text_key = ((row.get("video_id") or "").strip(), normalized_text)
        if text_key in seen_texts:
            removed_duplicate_text += 1
            continue

        if comment_id:
            seen_ids.add(comment_id)
        seen_texts.add(text_key)

        row["spam"] = "No"
        row["review_label"] = "Yes"
        if not channel:
            raise ValueError("A retained comment is missing its channel_name.")
        channel_rows[channel].append((row_index, row))

if not channel_rows:
    raise ValueError("No non-spam Khasi comments were found to write.")

missing_channels = expected_channels - channel_rows.keys()
if missing_channels:
    print(
        "Warning: no eligible comments for channel(s): "
        + ", ".join(sorted(missing_channels))
    )

target_count = min(MAX_COMMENTS, sum(map(len, channel_rows.values())))
quotas = allocate_quotas(channel_rows, target_count)
selected = []

for channel, rows in channel_rows.items():
    quota = quotas[channel]
    if quota == len(rows):
        selected.extend(rows)
    elif quota == 1:
        selected.append(rows[len(rows) // 2])
    else:
        last_index = len(rows) - 1
        selected.extend(
            rows[index * last_index // (quota - 1)]
            for index in range(quota)
        )

selected.sort(key=lambda item: item[0])
assert len(selected) <= MAX_COMMENTS, "Selected more than MAX_COMMENTS"
for output_path in OUTPUT_FILES:
    with output_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(row for _, row in selected)

print(f"Saved {len(selected)} comments to {len(OUTPUT_FILES)} CSV files.")
for output_path in OUTPUT_FILES:
    print(f" - {output_path}")
print(f"Channels represented: {len(quotas)}")
print("\nComments kept per channel (eligible -> selected):")
selected_counts = Counter(row["channel_name"].strip() for _, row in selected)
for channel, rows in sorted(channel_rows.items()):
    print(f" - {channel}: {len(rows)} -> {selected_counts[channel]}")
print(f"\nSpam removed: {removed_spam}")
print(f"Duplicate comment IDs removed: {removed_duplicate_id}")
print(f"Duplicate text removed: {removed_duplicate_text}")
print(f"Blank / too short removed: {removed_blank}")
print(f"Not Khasi / not Latin script removed: {removed_not_khasi}")
if len(selected) < MIN_COMMENTS:
    print(
        f"Warning: only {len(selected)} eligible comments remain; "
        f"fewer than {MIN_COMMENTS}. Collect more videos/replies and rerun."
    )