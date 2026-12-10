#!/usr/bin/env python3
"""
ISOM5160 Homework 3 — Web-Attack Payload Triage Web App (Streamlit Cloud)
Course: ISOM5160-L3 Python Programming for Business Applications, Fall 2026
Student ID: 20104101
"""

import os
import time
import pandas as pd
import streamlit as st
from datasets import load_dataset
from transformers import pipeline

MODEL_ID = "froglab-test/web_attack_finetuned_model"
BASELINE_MODEL_ID = "distilbert/distilbert-base-uncased"
DATASET_ID = "YangYang-Research/web-attack-detection"
SPLIT_SEED = 42
DEFAULT_VAL_START = 12000
DEFAULT_VAL_END = 12100
MAX_INPUT_ROWS = 10000
MAX_LENGTH = 256

LABEL_MAP = {
    "0": "legit",
    "label_0": "legit",
    "legit": "legit",
    "benign": "legit",
    "1": "payload",
    "label_1": "payload",
    "payload": "payload",
}


def get_hf_token():
    """Retrieve HF_TOKEN from Streamlit secrets or environment variables without hardcoding."""
    try:
        token = st.secrets.get("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    return os.environ.get("HF_TOKEN")


def normalise_pred_label(raw_label):
    """Map model output labels (e.g., LABEL_0 / LABEL_1 / legit / payload) to legit or payload."""
    key = str(raw_label).strip().lower()
    return LABEL_MAP.get(key, key)


@st.cache_resource(show_spinner="Loading fine-tuned Hugging Face classifier...")
def load_finetuned_pipeline(model_id):
    """Load the fine-tuned text-classification pipeline on CPU."""
    token = get_hf_token()
    return pipeline(
        "text-classification",
        model=model_id,
        tokenizer=model_id,
        device=-1,
        token=token,
    )


@st.cache_resource(show_spinner="Loading baseline zero-shot comparison pipeline...")
def load_baseline_pipeline(model_id):
    """Load a second Hugging Face pipeline for baseline comparison."""
    token = get_hf_token()
    return pipeline(
        "zero-shot-classification",
        model=model_id,
        device=-1,
        token=token,
    )


@st.cache_data(show_spinner="Loading shuffled dataset from Hugging Face Hub...")
def load_shuffled_dataset():
    """Load and deterministically shuffle the cleaned dataset (seed=42) once."""
    ds = load_dataset(DATASET_ID, split="train")
    ds = ds.filter(lambda r: r["Sentence"] is not None and str(r["Sentence"]).strip() != "")
    return ds.shuffle(seed=SPLIT_SEED)


def get_validation_slice(start_idx, end_idx):
    """Extract a custom row range [start_idx, end_idx) from the shuffled dataset."""
    ds = load_shuffled_dataset()
    total = len(ds)
    safe_start = max(0, min(int(start_idx), total - 1))
    safe_end = max(safe_start + 1, min(int(end_idx), total))
    subset = ds.select(range(safe_start, safe_end))
    rows = []
    for offset, row in enumerate(subset):
        true_id = int(row["Label"])
        rows.append({
            "row_index": safe_start + offset,
            "text": str(row["Sentence"]),
            "true_id": true_id,
            "true_label": "payload" if true_id == 1 else "legit",
        })
    return rows, total


def predict_texts_with_progress(texts, clf, batch_size=32, show_progress=True):
    """Classify HTTP request lines using max_length=256 with an optional live Streamlit progress bar."""
    total = len(texts)
    if not show_progress or total <= batch_size:
        outputs = clf(texts, truncation=True, max_length=MAX_LENGTH, batch_size=batch_size)
        return [
            (text, normalise_pred_label(out["label"]), float(out["score"]))
            for text, out in zip(texts, outputs)
        ]

    progress_bar = st.progress(0.0, text=f"Processing 0 / {total:,} rows (0.0%)...")
    start_time = time.time()
    chunk_size = 128
    results = []

    for start in range(0, total, chunk_size):
        chunk = texts[start : start + chunk_size]
        outputs = clf(chunk, truncation=True, max_length=MAX_LENGTH, batch_size=batch_size)
        for text, out in zip(chunk, outputs):
            results.append((text, normalise_pred_label(out["label"]), float(out["score"])))

        done = min(start + len(chunk), total)
        elapsed = time.time() - start_time
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        pct = done / total
        progress_bar.progress(
            pct,
            text=f"Processed {done:,} / {total:,} rows ({pct:.1%}) — {rate:.1f} rows/s — ETA ~{eta:.0f}s",
        )

    progress_bar.empty()
    return results


def main():
    """Render the Streamlit web-attack payload triage application."""
    st.set_page_config(
        page_title="ISOM5160 HW3 — Web-Attack Payload Triage",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Web-Attack Payload Triage Assistant")
    st.caption(
        "ISOM5160 Homework 3 | Fine-Tuned `distilbert/distilbert-base-uncased` "
        "(12,000 train / 3,000 val, max_length=256, 99.03% val accuracy) | "
        "Decision-support only — human SOC review required."
    )

    with st.sidebar:
        st.header("📊 Training Summary")
        st.metric("Held-Out Val Accuracy", "99.03%", delta="Val Loss: 0.0277")
        st.markdown("---")
        st.markdown(
            f"**Base Model**  "
            f"`distilbert/distilbert-base-uncased`"
            f"**Hub Repository**  "
            f"`{MODEL_ID}`"
            f"**Dataset & Split**  "
            f"- Source: `{DATASET_ID}`"
            f"- Train Slice: `12,000` rows (`0`–`11,999`)"
            f"- Val Slice: `3,000` rows (`12,000`–`14,999`)"
            f"- Shuffle Seed: `{SPLIT_SEED}`"
            f"**Hyperparameters**  "
            f"- Learning Rate: `3e-5`"
            f"- Batch Size: `16`"
            f"- Max Sequence Length: `{MAX_LENGTH}`"
            f"- Best Checkpoint: `Epoch 2` (of 3)"
        )
        st.markdown("---")
        st.caption("⚠️ Decision-support triage only. Always confirm flagged traffic with SOC rules.")

    tab1, tab2 = st.tabs([
        "Single & Multi-Line Request Triage",
        "Held-Out Validation Benchmark",
    ])

    with tab1:
        st.subheader("Inspect Inbound HTTP Requests or Payloads (Single or Batch)")
        request_text = st.text_area(
            f"HTTP Request Line(s) / Query / Payload (1 line per request, up to {MAX_INPUT_ROWS:,} rows)",
            value="",
            height=200,
            placeholder="Enter a single request or multiple requests (one per line, up to 10,000 rows)...",
        )

        compare_baseline = st.checkbox(
            "Compare against unfinetuned baseline pipeline (single-line mode only)",
            value=False,
        )

        if st.button("Classify Request(s)", type="primary"):
            lines = [line.strip() for line in request_text.splitlines() if line.strip()]
            if not lines:
                st.warning("Please enter at least one HTTP request or payload line.")
            elif len(lines) > MAX_INPUT_ROWS:
                st.error(
                    f"Input contains {len(lines):,} non-empty lines, exceeding the "
                    f"maximum limit of {MAX_INPUT_ROWS:,} rows. Please trim your input and retry."
                )
            else:
                try:
                    clf = load_finetuned_pipeline(MODEL_ID)

                    if len(lines) == 1:
                        _, label, score = predict_texts_with_progress(
                            lines, clf, batch_size=1, show_progress=False
                        )[0]
                        col1, col2 = st.columns(2)
                        with col1:
                            if label == "payload":
                                st.error("Prediction: **PAYLOAD (Web Attack)**")
                            else:
                                st.success("Prediction: **LEGIT (Benign Traffic)**")
                        with col2:
                            st.metric("Model Confidence", f"{score:.2%}")

                        if compare_baseline:
                            zs = load_baseline_pipeline(BASELINE_MODEL_ID)
                            zs_out = zs(
                                lines[0],
                                candidate_labels=["legitimate web request", "web attack payload"],
                                truncation=True,
                                max_length=MAX_LENGTH,
                            )
                            top_zs_label = zs_out["labels"][0]
                            top_zs_score = float(zs_out["scores"][0])
                            st.info(
                                f"Unfinetuned Baseline (`{BASELINE_MODEL_ID}`): "
                                f"**{top_zs_label}** (confidence={top_zs_score:.2%})"
                            )
                    else:
                        results = predict_texts_with_progress(
                            lines, clf, batch_size=32, show_progress=True
                        )

                        records = []
                        payload_count = 0
                        for idx, (text, label, score) in enumerate(results, start=1):
                            if label == "payload":
                                payload_count += 1
                            records.append({
                                "Row #": idx,
                                "Request / Payload": text,
                                "Prediction": label,
                                "Confidence": round(score, 4),
                            })

                        legit_count = len(lines) - payload_count
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Total Rows Classified", f"{len(lines):,}")
                        m2.metric("Flagged Payloads", f"{payload_count:,}")
                        m3.metric("Legit Requests", f"{legit_count:,}")

                        df_results = pd.DataFrame(records)
                        st.dataframe(df_results, use_container_width=True)

                        csv_bytes = df_results.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="Download Triage Results (CSV)",
                            data=csv_bytes,
                            file_name="web_attack_triage_results.csv",
                            mime="text/csv",
                        )
                except Exception as exc:
                    st.error(f"Inference error: {exc}")

    with tab2:
        st.subheader("Custom Held-Out Validation Benchmark")
        st.info(
            f"Note: Indices `0` to `11,999` (after `.shuffle(seed={SPLIT_SEED})`) were used for training. "
            f"Select any row range from `12,000` onward for a strictly disjoint held-out evaluation."
        )

        c1, c2 = st.columns(2)
        with c1:
            start_row = st.number_input(
                "From row index (inclusive)",
                min_value=0,
                max_value=625785,
                value=DEFAULT_VAL_START,
                step=100,
            )
        with c2:
            end_row = st.number_input(
                "To row index (exclusive)",
                min_value=1,
                max_value=625787,
                value=DEFAULT_VAL_END,
                step=100,
            )

        selected_count = int(end_row) - int(start_row)
        if selected_count <= 0:
            st.warning("'To row index' must be strictly greater than 'From row index'.")
        elif selected_count > MAX_INPUT_ROWS:
            st.warning(
                f"Selected range spans {selected_count:,} rows, exceeding the "
                f"{MAX_INPUT_ROWS:,}-row cap per benchmark run."
            )
        else:
            if start_row < 12000:
                st.warning(
                    "⚠️ Range overlaps with training rows (`0`–`11,999`). "
                    "Use `start >= 12000` for an unbiased held-out score."
                )

            if st.button(f"Run Validation Benchmark ({selected_count:,} rows)"):
                try:
                    clf = load_finetuned_pipeline(MODEL_ID)
                    samples, total_rows = get_validation_slice(start_row, end_row)
                    texts = [s["text"] for s in samples]

                    results = predict_texts_with_progress(
                        texts, clf, batch_size=32, show_progress=True
                    )

                    records = []
                    correct = 0
                    for s, (_, pred_label, score) in zip(samples, results):
                        is_match = pred_label == s["true_label"]
                        if is_match:
                            correct += 1
                        records.append({
                            "Dataset Row": s["row_index"],
                            "Request (truncated)": s["text"][:100],
                            "True Label": s["true_label"],
                            "Predicted": pred_label,
                            "Confidence": round(score, 4),
                            "Match": "Yes" if is_match else "No",
                        })

                    acc = correct / len(samples)
                    st.metric(
                        f"Accuracy on Rows {start_row:,}–{start_row + len(samples) - 1:,} (of {total_rows:,})",
                        f"{acc:.2%}",
                        delta=f"{correct:,}/{len(samples):,} correct",
                    )
                    df_val = pd.DataFrame(records)
                    st.dataframe(df_val, use_container_width=True)
                except Exception as exc:
                    st.error(f"Benchmark error: {exc}")


if __name__ == "__main__":
    main()