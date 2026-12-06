# Data Sources And Terms

Checked on 2026-07-28.

The repository-level `LICENSE` applies to the authors' source code and prompt
templates. It does not relicense the third-party evaluation data in `data/`.
Each data file remains subject to its upstream terms. The packaged CSVs add
task-normalization and prompt-rendering fields but do not change ownership of
the underlying examples.

| Packaged file | Upstream source | Upstream license status | Packaged transformation |
| --- | --- | --- | --- |
| `data/arc_challenge.csv` | AllenAI `ai2_arc`, ARC-Challenge test split | The official dataset card declares CC BY-SA 4.0. The ARC paper also describes the question set as public-domain. This package conservatively records CC BY-SA 4.0. | Converted to the shared four-label CSV schema; rows without exactly four options remain in the file but are excluded by the evaluation code. |
| `data/hellaswag.csv` | `rowanz/hellaswag`, validation split | MIT License in the upstream repository. | Converted to the shared four-label CSV schema. Duplicate packaged `item_id` values are resolved by retaining the last CSV occurrence, as documented in `data/README.md`. |
| `data/semeval2018_eioc.csv` | SemEval-2018 Task 1, Affect in Tweets, English emotion-intensity ordinal classification | The task paper states that the data is freely available, but no standalone dataset SPDX license was located. Original task and platform terms apply. | Four emotion subsets were combined and converted to the shared four-label CSV schema. |
| `data/semeval20.csv` | SemEval-2020 Task 7, Humicroedit, Subtask 1 test split | The official task repository and the SemEvalWorkshop dataset card do not specify a standalone license; the card reports `unknown`. Original task terms apply. | Converted to the paper's four ordinal labels while retaining item-level grades used by the human-agreement analysis. |
| `data/semeval21.csv` | SemEval-2021 Task 7, HaHackathon | No standalone dataset SPDX license was located in the official task materials. Original task terms apply. | Converted to the paper's four ordinal labels and shared CSV schema. |

The HellaSwag copyright and MIT text is preserved in
`licenses/HELLASWAG_MIT.txt`. ARC attribution and modification details are
preserved in `licenses/ARC_CC_BY_SA_4.0_NOTICE.txt`.

## Source Locations

- ARC-Challenge: `https://huggingface.co/datasets/allenai/ai2_arc`
- HellaSwag: `https://github.com/rowanz/hellaswag`
- SemEval-2018 Task 1: `https://www.saifmohammad.com/WebPages/affectintweets.htm`
- SemEval-2020 Task 7: `https://github.com/n-hossain/semeval-2020-task-7-humicroedit`
- SemEval-2021 Task 7: `https://semeval.github.io/SemEval2021/tasks.html`

The SemEval-2018 data contains public social-media text and handles. Users of
the data are responsible for complying with the original dataset terms,
applicable platform terms, and appropriate research-ethics practices.

Bibliographic attributions are provided in `CITATIONS.bib`.
