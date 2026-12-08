# Welcome to Attention50 👋

The **Attention** project is a deep learning and natural language processing challenge from Harvard's **CS50's Introduction to Artificial Intelligence with Python** that uses a pre-trained `bert-base-uncased` masked language model (`TFBertForMaskedLM`) to predict `[MASK]` tokens and visualize self-attention weights. Given a sentence containing `[MASK]`, the program predicts the top candidate words and generates grayscale attention diagrams across every transformer layer and attention head so you can inspect which tokens attend to one another and document linguistic patterns in `analysis.md`.

## ✨ Key Features

- **Mask Token Indexing (`get_mask_token_index`):** Locates the token index matching `mask_token_id` in the tokenized model input (or returns `None` if absent).
- **Grayscale Score Mapping (`get_color_for_attention_score`):** Maps attention weights in `[0.0, 1.0]` to `(r, g, b)` grayscale tuples in `[0, 255]`.
- **Full Layer & Head Visualization (`visualize_attentions`):** Iterates across all transformer layers and attention heads (1-indexed) and renders `Attention_Layer{L}_Head{H}.png` diagrams with labeled token rows and columns.
- **Attention Head Analysis (`analysis.md`):** Documents distinct syntactic/semantic head behaviors verified across multiple `[MASK]` example sentences.

## 📁 Project Structure

```text
attention/
├── assets/
│   └── fonts/          # Font file(s) used to render diagram labels
├── mask.py             # Masked language modeling & self-attention diagram generator
├── analysis.md         # Findings and example sentences for two attention heads
├── requirements.txt    # Python dependencies (tensorflow, tf-keras, transformers, pillow)
└── README.md           # Project overview and usage guide
