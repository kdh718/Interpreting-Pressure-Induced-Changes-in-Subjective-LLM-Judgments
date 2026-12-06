# Evaluation Data

These five CSV files preserve the exact evaluation items and reference labels
used for the reported experiments. Their hashes, raw row counts, and effective
evaluation counts are recorded in `DATASET_MANIFEST.csv`.

The submitted SemEval-2020 and SemEval-2021 files expose the paper's numeric
four-label reference directly in `gold_label`. Obsolete textual-label and
binary-task columns were removed. SemEval-2020 retains `parsed_grades` because
Experiment 4 uses the empirical human rating distribution.

Upstream sources, citations, transformation notes, and license status are
documented in `../DATA_LICENSES.md` and `../CITATIONS.bib`. The repository-level
software license does not relicense these third-party datasets.

The reported dataset sizes differ from two raw CSV row counts:

- ARC-Challenge uses the 1,165 rows with exactly four answer options from the
  1,172-row source CSV.
- HellaSwag contains 10,042 rows but 9,609 unique public `item_id` values. The
  saved pipeline output retains the last CSV occurrence for each duplicate ID,
  matching the 9,609-item evaluation universe reported in the paper.
- Sem-Humor is the item-wise union of SemEval-2020 (3,024 items) and
  SemEval-2021 (5,737 items), for 8,761 items in total.

By default, the submitted code reads this directory. Set
`SUPPLEMENT_DATA_DIR` only when intentionally substituting another copy.
