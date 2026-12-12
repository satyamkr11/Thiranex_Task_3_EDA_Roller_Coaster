# Roller coaster exploratory data analysis

**Thiranex Internship · Task 3** · Satyam Kumar Singh

An exploratory analysis of speed, height, manufacturer, location, and ride status. The [original notebook](Thiranex_Task_3_EDA_Roller_Coaster.ipynb) remains available. The [reproducible notebook](Coaster_Analysis_Reproducible.ipynb) and CLI correct a height-coverage issue and make sample sizes visible alongside correlations.

## Verified findings

| Metric | Result |
| --- | ---: |
| Bundled source rows × columns | 1,087 × 56 |
| Exact duplicate rows | 0 |
| Rows flagged by shared name + location + opening date | 59 |
| Usable positive heights, before → after normalization | 171 → 965 |
| Coasters with both a usable height and speed | 904 |
| Height–speed Pearson r, full paired sample | 0.3125 |
| Height–speed Spearman ρ, full paired sample | 0.8546 |
| Pearson r without the largest recorded height, n = 903 | 0.8617 |
| Median recorded speed, n = 937 | 49.7 mph |

The supplied ``height_ft`` is populated for meter-tagged rows but missing for feet-tagged rows. The new analysis retains feet measurements and converts meters using 1 ft = 0.3048 m. It does not silently remove the influential 3,937-ft value recorded for Smoky Mountain Alpine Coaster: the main result retains it, and a labelled sensitivity check reports the association without it. Formula Rossa is the fastest in this snapshot, not necessarily a current global record.

![Height and speed scatterplot with logarithmic height axis, and Pearson matrix with per-pair sample sizes](docs/coaster_relationships.png)

## Workflow and limits

CSV → source quality checks → exact deduplication → unit normalization → descriptive tables → pairwise correlations and sample counts → visualization and sensitivity check.

The 59 rows with repeated complete ride keys are flagged but retained: repeated identifiers alone do not justify deleting versions or reopenings. Correlation uses available pairs and is descriptive, not causal. Missingness is uneven (122 heights, 150 speeds, 725 G-force measurements after cleaning), and the unusual alpine height may represent a different measurement convention. The original snapshot is not a current operational inventory.

Input: [coaster_db.csv](coaster_db.csv), preserved from the original project. A likely upstream source is [Rob Mulla’s Roller Coaster Database](https://www.kaggle.com/datasets/robikscube/rollercoaster-database); the exact upstream version and data license were not independently verified. See the repository [license](LICENSE) and verify dataset reuse terms separately.

## Reproduce

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python coaster_analysis.py coaster_db.csv --out outputs
```

Tested with Python 3.13 and the bundled dataset. The output directory contains the quality report, Pearson correlations and paired counts, category frequencies, and chart. To run the new notebook in Jupyter or Colab, use the repository as the working directory and install ``requirements.txt`` in the notebook kernel.
