# Annotation guide: gold set

This guide is for the people who label papers for the gold set (PLAN.md §4, item 1). The gold set measures how often the extractor recovers the facets a paper states. Its result is the extraction accuracy r used in P(open), so labels must reflect what the text says, not what a reader could infer.

## What you get

- An annotation file (`<topic>_annotate.csv` or `.jsonl`) with 100 papers drawn at random from one built map.
- A definitions file (`<topic>_dimensions.json`) listing each dimension, its values and labels.
- Columns: `id`, `year`, `title`, `abstract`, then for each dimension a value column (`<dim>`, one value id, `none`, or two ids joined by `|`) and a quote column (`<dim>__quote`), then `limitation`.

Do not look at any extraction output, the map, or the pipeline's results while you annotate. The export does not include them, and you must not go looking for them.

## What you label

Read the title and abstract only. Do not open the full text, other versions of the paper, or citing papers. The extractor sees the abstract, and the gold set measures the extractor, so the abstract is the evidence.

For each paper:

1. **Each dimension.** Write the value id from the definitions file that the text states, or `none`. Do this for every dimension in the file.
2. **Quote.** For each dimension where you wrote a value, copy the fragment that supports it into `<dim>__quote`. For `none`, leave the quote empty.
3. **Limitation.** If the authors state a limitation, copy one sentence into `limitation`, verbatim. If none is stated, leave it empty.

Do not summarise, paraphrase, or correct the text. Nothing you type in a quote or limitation cell is your own wording.

## What counts as "stated"

A value is stated when the title or abstract says it, directly or through an unambiguous description of the same thing.

- Stated: "We fine-tune Llama-2 on 10k examples" gives `ft` for a dimension whose value is "fine-tuning", because the description is unambiguous.
- Not stated: a value you can guess from the field. "LLMs make things up, a known problem" does not give a method value, even if you would guess one.
- Not stated: a generic term that fits several values. "Language models" does not give a model-family value when the abstract does not say which family.
- Not stated: a value that appears only as background or as a related method. "Retrieval-augmented generation is a popular fix" is background, not the method of this paper, unless the paper's own work uses it.

When in doubt, write `none`. A missed value is a recall error the study reports. A value you add without support is a precision error, and it also inflates the gold set.

## Not stated is its own label

`none` means "the title and abstract do not state a value for this dimension". It is a label you must write on purpose, not a blank: an empty value cell is rejected when the file is loaded. Never pick a value just to fill the cell; `none` is the right answer whenever the text does not state one (see the rules above).

## Papers with more than one value

A paper may name several values for one dimension, for example two methods or three tasks. Record **one** value in the usual case: the primary value, the one the paper's central claim is about. Apply these rules in order:

1. The value the title is about.
2. The value that the abstract's main result or main contribution is about.
3. The value that appears first in the abstract.

Record **two** values only when the paper clearly states both as its own work and neither is primary (for example a method that is explicitly both retrieval-based and fine-tuned, or a benchmark that explicitly covers two tasks equally). Write both ids in the value cell joined by `|`, for example `rag|ft`; the order does not matter. Put one quote per value in the quote cell, joined by ` || ` (space, two bars, space). Each quote must still be an exact substring of the abstract. Never record more than two values and never combine `none` with a value. If the paper has three or more values, or you are unsure that both are central, record the primary value only.

The extractor assigns one value per dimension, and it is counted correct when it matches either of your two values.

## Limitations

Copy one sentence, verbatim, from the abstract, that states a limitation, weakness, or restriction of scope written by the authors (for example "Our experiments cover only English."). Rules:

- Choose the most specific limitation if there are several.
- Do not copy future-work suggestions ("future work should extend this to other languages") unless the same sentence also states a limitation.
- Do not write a limitation yourself. If the abstract has none, leave the cell empty.
- Copy the sentence exactly, including punctuation and capitalisation. If the sentence is long, copy it whole anyway.

## Quotes

- Copy exactly. A quote must be a substring of the title or abstract: same characters, same case, same punctuation. Do not add `...`, brackets, or corrections.
- Keep it short: the smallest clause that supports the value. Usually 5 to 25 words.
- Paste, then search the abstract for the pasted text (Ctrl-F). If it is not found, fix it. The scoring step rejects quotes that do not match, and they are listed in the results.

## Ambiguous cases

| Situation | Decision |
| --- | --- |
| The abstract is missing or empty | Do not annotate. Skip the paper and report its id. |
| The paper is not about the topic at all | Annotate `none` on every dimension and leave limitation empty. |
| The abstract states the value only in a negative form ("we do not use RAG") | `none`, unless the dimension's definition says otherwise. |
| Values still tied after the primary-value rules | Pick the one that appears first in the abstract, and note the paper id. |
| The value fits a definition only by a stretch | `none`, and note the paper id for the adjudicator. |
| A limitation appears mid-sentence with a result | Copy the whole sentence, then stop. |

## Two annotators and adjudication

Each topic is annotated by two annotators, A and B, working independently.

1. **Independent work.** A and B label the same 100 papers without seeing each other's files. No discussion until both have finished every row.
2. **Agreement.** Run `python -m eval.score_gold agreement A.csv B.csv`. This gives Cohen's kappa for each dimension (labels include `none`).
3. **Adjudication.** Rows where A and B differ are sent to an adjudicator. The adjudicator is a third person who did not annotate the paper. The adjudicator applies this guide to the paper; a majority vote is not used.
   - A value against `none`: check whether the value is stated. If it is, take the value and its quote from whoever found it. If not, `none`.
   - Two different values: apply the primary-value rules, or record both with `|` if the paper clearly states both.
   - Limitation differs: take the sentence that best matches the definition above; empty is allowed.
4. **Gold file.** The adjudicator writes the agreed labels to `<topic>_adjudicated.csv` (same columns). This is the only file used for the accuracy score. Keep A's and B's files as they are.
5. **Dropped papers.** A paper that cannot be adjudicated (abstract unreadable, not in English, duplicate) is dropped and its id is written in the adjudication notes. Do not replace it with another paper. The final gold size is the number adjudicated, and the report states it.

## Kappa thresholds

Report kappa per dimension. A kappa below 0.6 on a dimension means the definitions are not clear enough for that dimension. Stop the labelling for that dimension, tighten its definition in the definitions file (with a worked example from the disagreements), and restart the dimension for both annotators. Report the restart in the results.

## Targets

- 3 topics, 100 papers each, 2 annotators per topic: 600 independent annotations.
- Stratified by year (the export does this), so the sample matches the map's year profile.
- Sample sizes are fixed before annotation starts. Do not add or drop papers to change a result.
