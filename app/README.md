# Distilled sentiment app

Type a sentence; the BERT-base teacher and its distilled students (BERT-mini, BERT-tiny, plus the no-teacher BERT-mini baseline) classify it side by side with CPU latency.

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python .venv/bin/python transformers gradio datasets
    .venv/bin/python app.py            # http://127.0.0.1:7860
    .venv/bin/python check_models.py   # optional: re-check SST-2 accuracy of every model

The teacher downloads from the Hugging Face Hub on first run (~420 MB). The students live in `models/` (trained on a Colab T4 with the seed-0 recipe from `../results/distillation.ipynb`); any missing student is skipped.
