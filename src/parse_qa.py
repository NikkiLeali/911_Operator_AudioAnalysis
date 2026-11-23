# src/parse_qa.py

'''
extract QA evaluation information from data/00_qa/
output goes to data/05_descriptive_stats/qa_data.csv
'''

import csv
import re
from pathlib import Path

import pdfplumber
from utils import get_call_id


QA_DIR = Path("data/00_qa")
OUTPUT_DIR = Path("data/05_descriptive_stats")
OUTPUT_FILE = OUTPUT_DIR / "qa_data.csv"

# section 4 of QA pdfs hold call taker performance questions
SECTION_4 = [f"4.{i}" for i in range(1, 9)]

FIELDS = [
    "call_id",
    "call_taker",
    "evaluation_status",
    "earliest_recording",
    "evaluator",
    "total_score_pct",
    "points_earned",
    "points_possible",
    "evaluation_datetime",
]

for ref in SECTION_4:
    key = ref.replace(".", "_")
    FIELDS += [f"q{key}_answer", f"q{key}_score", f"q{key}_max"]


def extract_field(pattern, text):
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1).strip() if match else None


def parse_pdf(pdf_path):
    call_id = get_call_id(pdf_path)

    with pdfplumber.open(pdf_path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        tables = [
            table
            for page in pdf.pages
            for table in page.extract_tables()
        ]

    row = dict.fromkeys(FIELDS)
    row["call_id"] = call_id

    # extract general evaluation information
    row["call_taker"] = extract_field(
        r"Evaluation\s*of:\s*([^\n]+)", text
    )
    row["evaluation_status"] = extract_field(
        r"Evaluation\s*status:\s*([^\n]+)", text
    )
    row["earliest_recording"] = extract_field(
        r"Earliest\s*recording:\s*(\d{1,2}/\d{1,2}/\d{4}\s*(?:\d{1,2}):\d{2}:\d{2})",
        text
    )
    row["evaluator"] = extract_field(
        r"Evaluation\s*carried\s*out\s*by:\s*([^\n]+)", text
    )

    score = re.search(
        r"Score\s*(\d+(?:\.\d+)?)\s*%\s*\((\d+)\s*/\s*(\d+)\)",
        text,
        re.IGNORECASE
    )
    if score:
        row["total_score_pct"] = score.group(1)
        row["points_earned"] = score.group(2)
        row["points_possible"] = score.group(3)

    # extract section 4 from table
    for table in tables:
        if not table:
            continue

        for cells in table:
            if not cells:
                continue

            cells = [(str(c).strip() if c is not None else "") for c in cells]

            # section 4 scoring rows
            ref = cells[0]
            if ref in SECTION_4 and len(cells) >= 4:
                key = ref.replace(".", "_")
                row[f"q{key}_answer"] = cells[2]

                points = re.fullmatch(
                    r"(\d+)\s*/\s*(\d+)", cells[3]
                )
                if points:
                    row[f"q{key}_score"] = points.group(1)
                    row[f"q{key}_max"] = points.group(2)

            # bottom notes table: date/time is fourth column
            if len(cells) >= 4:
                timestamp = re.search(
                    r"\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}:\d{2}",
                    cells[3]
                )
                if timestamp:
                    row["evaluation_datetime"] = timestamp.group(0)

    return row


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(
        (p for p in QA_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: int(get_call_id(p))
    )

    rows = []

    for pdf_path in pdf_files:
        try:
            row = parse_pdf(pdf_path)
            rows.append(row)

            # flag missing fields
            required = [
                "call_taker", "earliest_recording",
                "total_score_pct"
            ]
            missing = [key for key in required if not row[key]]
            if missing:
                print(f"WARNING {pdf_path.name}: missing {missing}")

            missing_section4 = [
                ref for ref in SECTION_4
                if row[f"q{ref.replace('.', '_')}_answer"] is None
            ]
            if missing_section4:
                print(f"WARNING {pdf_path.name}: missing section 4 {missing_section4}")

        except Exception as e:
            print(f"ERROR {pdf_path.name}: {e}")

    # save all evaluations in one CSV
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Processed {len(rows)} of {len(pdf_files)} PDFs")
    print(f"Saved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
