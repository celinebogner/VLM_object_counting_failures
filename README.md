# Investigating Counting Errors in Vision-Language Models

## Research Question

Why do vision-language models miscount? This project investigates whether counting errors in Molmo2-4B can be attributed to approximate numerical estimation, object individuation failure, or enumeration and numerical readout failure. The experiment compares direct counting and point-then-count across 400 controlled synthetic dot images.

## Main Findings

Molmo2-4B achieved 73.5% accuracy during direct counting and 100% accuracy when prompted to point before counting, successfully localizing all 4,200 ground-truth dots. These findings weaken a general visual individuation failure account but do not distinguish biased approximate estimation from enumeration or numerical readout failure.

## Report

[Read the full project report (PDF)](report/VLM_Counting.pdf)

## Reproducing the Experiment

Run the following steps in order:

1. **Generate stimuli:** Run `python src/generate.py` to generate the 400 synthetic dot images and their corresponding ground-truth metadata.

2. **Run model inference:** Open `molmo_counting.ipynb` in Google Colab with a GPU runtime and execute the notebook. This evaluates Molmo2-4B under both prompting conditions, saves raw model responses, and extracts numerical answers and point coordinates.

3. **Analyze results:** Run `analysis.ipynb` using the generated stimulus metadata and parsed model responses. This reproduces the numerical accuracy, error distributions, response variability, and spatial localization analyses, along with their associated figures.

The experiment uses deterministic stimulus generation, a pinned model revision, greedy decoding, and recorded inference settings to support reproducibility. Model inference was originally conducted on an NVIDIA L4 GPU in Google Colab.