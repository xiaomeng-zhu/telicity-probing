import csv
import re
from pathlib import Path

# Run from the repository root.
source = Path("English_test/data/English_Survey_Qualtrics_summary.csv")
output = Path("english_acceptability_pairs.csv")

fields = [
    "question_number",
    "sentence_in",
    "sentence_for",
    "category",
    "expected_choice",
    "human_judgment",
    "human_for_fraction",
]

blank = re.compile(r"[ \t]*___[ \t]*")

with (
    source.open(encoding="utf-8-sig", newline="") as infile,
    output.open("w", encoding="utf-8", newline="") as outfile,
):
    writer = csv.DictWriter(outfile, fieldnames=fields)
    writer.writeheader()

    for row in csv.DictReader(infile):
        sentence = row["sentence"]
        question_number = row["QuestionNumber"]
        if len(blank.findall(sentence)) != 1:
            raise ValueError(f"Expected one blank in question {question_number}")

        for_fraction = float(row["response"])
        if for_fraction > 0.5:
            human_judgment = "for"
        elif for_fraction < 0.5:
            human_judgment = "in"
        else:
            human_judgment = "tie"

        writer.writerow({
            "question_number": question_number,
            "sentence_in": blank.sub(" in ", sentence),
            "sentence_for": blank.sub(" for ", sentence),
            "category": row["category"],
            "expected_choice": row["expected choice"],
            "human_judgment": human_judgment,
            "human_for_fraction": row["response"],
        })