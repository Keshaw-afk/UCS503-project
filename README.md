# Distilling BERT for Sentiment

A movie-review sentiment classifier shrunk with **knowledge distillation**: a small BERT-mini "student" (11.2M parameters) learns from a BERT-base "teacher" (109.5M). A Gradio web app runs the teacher and the students side by side on a CPU and shows each model's label, confidence and latency.

| Model | Parameters | Size | Test accuracy (SST-2) | CPU latency |
|:---|:---:|:---:|:---:|:---:|
| Teacher: BERT-base | 109.5M | 418 MB | 92.43% | 125 ms |
| Student: BERT-mini (distilled) | 11.2M | 43 MB | 86.39% | 6.4 ms |
| Student: BERT-tiny (distilled) | 4.4M | 17 MB | 82.53% | 2.8 ms |

Student accuracy is the mean of 3 training runs; latency is one sentence on one CPU thread.

## Repository layout

| Path | Contents |
|:---|:---|
| `app/` | Gradio app (`app.py`), accuracy check (`check_models.py`) and the three trained students in `app/models/` |
| `results/` | Training notebook (`distillation.ipynb`, run on a Colab T4), results tables, plots and a short report |

## Run the app

```bash
cd app
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python transformers gradio datasets
.venv/bin/python app.py            # open http://127.0.0.1:7860
.venv/bin/python check_models.py   # optional: re-check each model's SST-2 accuracy
```

The teacher (`textattack/bert-base-uncased-SST-2`, ~420 MB) downloads from the Hugging Face Hub on first run.

Built for UCS503 Software Engineering.
