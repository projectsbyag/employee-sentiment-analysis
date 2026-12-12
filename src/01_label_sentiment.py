import os
import re
import quopri
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

def decode_qp(text: str) -> str:
    """Safely decode quoted-printable artifacts (=20, =\\n, etc.) in raw emails."""
    if not isinstance(text, str):
        return ""
    try:
        # Remove soft line breaks and decode quoted-printable bytes
        cleaned = re.sub(r'=\r?\n', '', text)
        decoded = quopri.decodestring(cleaned.encode('utf-8', errors='ignore')).decode('utf-8', errors='replace')
        # Normalize whitespace
        return re.sub(r'\s+', ' ', decoded).strip()
    except Exception:
        return re.sub(r'\s+', ' ', text).strip()

def main():
    input_path = "data/test.csv"
    output_path = "data/labeled_messages.csv"

    print(f"Loading raw dataset from {input_path}...")
    df = pd.read_csv(input_path)

    # 1. Clean text and dates
    df['clean_subject'] = df['Subject'].replace('(No Subject)', '').apply(decode_qp)
    df['clean_body'] = df['body'].apply(decode_qp)
    df['full_text'] = (df['clean_subject'] + ". " + df['clean_body']).str.strip('. ').str.strip()

    # Basic text & metadata features for Task 2 & Task 6
    df['date'] = pd.to_datetime(df['date'])
    df['year_month'] = df['date'].dt.to_period('M').astype(str)
    df['has_subject'] = (df['Subject'].str.strip() != '(No Subject)').astype(int)
    df['char_length'] = df['clean_body'].str.len()
    df['word_count'] = df['clean_body'].str.split().str.len()

    # 2. Load PyTorch 3-class Sentiment Model
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    print(f"Loading PyTorch model: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # Label mapping for cardiffnlp/twitter-roberta-base-sentiment-latest: 0=Negative, 1=Neutral, 2=Positive
    id2label = {0: "Negative", 1: "Neutral", 2: "Positive"}
    score_map = {"Positive": 1, "Neutral": 0, "Negative": -1}

    # 3. Batch Inference
    texts = df['full_text'].tolist()
    batch_size = 32
    sentiments = []
    confidences = []

    print(f"Running sentiment inference on {len(texts)} messages (device: {device})...")
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            ).to(device)

            outputs = model(**encoded)
            probs = softmax(outputs.logits.cpu().numpy(), axis=1)

            for p in probs:
                pred_idx = int(np.argmax(p))
                max_prob = float(p[pred_idx])
                label = id2label[pred_idx]

                # Enforce Neutral when confidence is low (< 0.55) to reduce false positives/negatives
                if label != "Neutral" and max_prob < 0.55:
                    label = "Neutral"

                sentiments.append(label)
                confidences.append(round(max_prob, 4))

            if (i // batch_size) % 10 == 0:
                print(f"  Processed {min(i + batch_size, len(texts))}/{len(texts)} messages...")

    # 4. Append results and save
    df['sentiment'] = sentiments
    df['sentiment_confidence'] = confidences
    df['sentiment_score'] = df['sentiment'].map(score_map)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    print("\n--- Task 1 Complete ---")
    print(f"Saved augmented dataset to: {output_path}")
    print("\nSentiment Distribution:")
    print(df['sentiment'].value_counts())
    print("\nPercentage Breakdown:")
    print((df['sentiment'].value_counts(normalize=True) * 100).round(2))

if __name__ == "__main__":
    main()
