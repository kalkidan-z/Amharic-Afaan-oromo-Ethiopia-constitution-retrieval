```markdown
# Amharic-Afaan-oromo-Ethiopia-constitution-retrieval

Cross-lingual Amharic–Afaan Oromoo constitutional passage retrieval on the FDRE Constitution using TF-IDF baselines, LaBSE embeddings, 4-way evaluation, and a Streamlit demo.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/18OM1so952-Bgyc4S96PONdU7jqyIXuCS)

## Repository Structure

```text
├── app.py                        # Streamlit demonstration app
├── eval_4way.py                  # 4-way cross-lingual evaluation script
├── requirements.txt              # Python dependencies
├── data/
│   ├── raw/                      # Source PDF, notes, and raw extracts
│   └── processed/                # Normalized Amharic/Oromo passages & queries
├── docs/
│   └── Group3_Amharic_Oromoo_CLIR_Report.docx
├── notebooks/
│   └── data_preparation.ipynb    # Corpus preparation and alignment notebook
├── results/
│   ├── eval_4way_summary.csv
│   ├── eval_4way_by_split.csv
│   └── eval_per_query_predictions.csv
└── src/
    └── evaluation.py             # Retrieval and evaluation utilities

```

## Setup & Usage

```bash
pip install -r requirements.txt
python eval_4way.py
streamlit run app.py

```

## Team & Responsibilities

* **Kalkidan Zeleke** — Team Lead; repository setup, integration, and documentation
* **Hawi Alemu** — Amharic text extraction and normalization
* **Mahelet Yared** — Afaan Oromoo text, bilingual queries, and alignment
* **Yeabsira Getahun** — TF-IDF baseline and evaluation notes
* **Mihiret Mekonnen** — LaBSE retrieval, 4-way evaluation, and error analysis
* **Lidiya Sisay** — Streamlit demonstration and testing

## Report

See `docs/Group3_Amharic_Oromoo_CLIR_Report.docx` for the full methodology, experiments, and findings.

```

```
