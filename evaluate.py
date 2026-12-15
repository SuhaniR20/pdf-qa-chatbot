"""Check how often search finds the correct page.

Usage:  python evaluate.py your.pdf questions.csv
"""
import csv
import sys

from rag import build_vectors, make_chunks, read_pdf, search

TOP_K = 4

if len(sys.argv) != 3:
    sys.exit("Usage: python evaluate.py your.pdf questions.csv")

pages = read_pdf(sys.argv[1])
with open(sys.argv[2], newline="", encoding="utf-8-sig") as f:
    tests = list(csv.DictReader(f))
if not pages or not tests:
    sys.exit("The PDF has no readable text, or the CSV has no questions.")

for size in (500, 800, 1200):
    chunks = make_chunks("doc.pdf", pages, size=size)
    vectors = build_vectors(chunks)
    missed = []
    for test in tests:
        found = search(test["question"], chunks, vectors, TOP_K)
        if int(test["page"]) not in [c["page"] for c in found]:
            missed.append(test["question"])
    hits = len(tests) - len(missed)
    print(f"\nChunk size {size}: correct page found for {hits} of {len(tests)} questions")
    for question in missed:
        print("  missed:", question)
