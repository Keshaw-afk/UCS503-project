"""Sentiment app: the BERT-base teacher next to its distilled students, with per-sentence CPU latency.

Run:  .venv/bin/python app.py        then open http://127.0.0.1:7860
"""
import os, time
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_LEN = 64
# Same setting as the report's latency numbers: batch 1, one CPU thread.
torch.set_num_threads(1)

# name -> (source, description, SST-2 test accuracy of these exact weights: the seed-0 runs in results.csv)
MODELS = {
    "Teacher · BERT-base": ("textattack/bert-base-uncased-SST-2", "109M params · 418 MB", 92.43),
    "Distilled · BERT-mini (T=2, α=0)": (f"{HERE}/models/mini_kd", "11M params · 43 MB", 86.93),
    "Distilled · BERT-tiny (T=2, α=0)": (f"{HERE}/models/tiny_kd", "4.4M params · 17 MB", 82.45),
    "Baseline · BERT-mini (no teacher)": (f"{HERE}/models/mini_baseline", "11M params · 43 MB", 86.47),
}

tok = AutoTokenizer.from_pretrained("textattack/bert-base-uncased-SST-2")  # all four models share this vocabulary
loaded = {}
for name, (src, _, _) in MODELS.items():
    if src.startswith("/") and not os.path.isdir(src):
        print(f"skipping {name}: {src} not found")
        continue
    loaded[name] = AutoModelForSequenceClassification.from_pretrained(src).eval()
    print("loaded", name)


@torch.no_grad()
def classify(text):
    text = (text or "").strip()
    if not text:
        return [], {}
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    rows, teacher_ms = [], None
    for name, model in loaded.items():
        model(**inputs)  # warm-up so the timing is not the first call
        start = time.perf_counter()
        logits = model(**inputs).logits[0]
        ms = (time.perf_counter() - start) * 1000
        teacher_ms = teacher_ms or ms
        p_pos = logits.softmax(-1)[1].item()  # label 1 = positive for every model here
        label = "positive" if p_pos > 0.5 else "negative"
        _, desc, acc = MODELS[name]
        rows.append([name, label, f"{max(p_pos, 1 - p_pos):.1%}", f"{ms:.1f}", f"{teacher_ms / ms:.1f}×", f"{acc}%", desc])
    first = next(iter(loaded))
    p = loaded[first](**inputs).logits[0].softmax(-1)
    return rows, {"positive": p[1].item(), "negative": p[0].item()}


with gr.Blocks(title="Distilled Sentiment") as demo:
    gr.Markdown("## Distilled sentiment classifier\nType a movie-review sentence. Every model scores it on your CPU "
                "(one thread, batch of one), so you can see what the smaller models trade for their speed.")
    with gr.Row():
        text = gr.Textbox(label="Sentence", value="Great acting, but the plot goes nowhere.", lines=2, scale=4)
        teacher_label = gr.Label(label="Teacher's verdict", scale=2)
    btn = gr.Button("Classify", variant="primary")
    table = gr.Dataframe(headers=["Model", "Prediction", "Confidence", "Latency (ms)", "Speed-up", "Test accuracy", "Size"],
                         interactive=False, wrap=True)
    gr.Examples(["An absolutely wonderful film.", "Not as bad as I expected.", "A terrible waste of two hours.",
                 "Great acting, but the plot goes nowhere.", "I can't say I didn't enjoy it."], inputs=text)
    gr.Markdown("Test accuracy is on the 872-sentence SST-2 validation set (these exact weights; the report quotes the mean of 3 seeds: 86.4 / 82.5 / 86.2 for the students). "
                "Latency on a single sentence is noisy; click Classify again to re-measure.")
    for trigger in (btn.click, text.submit):
        trigger(classify, text, [table, teacher_label])
    demo.load(classify, text, [table, teacher_label])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
