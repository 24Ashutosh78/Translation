````md
# German-to-English Neural Machine Translation using Seq2Seq with Attention

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch)
![NLP](https://img.shields.io/badge/NLP-Neural%20Machine%20Translation-green?style=for-the-badge)
![Seq2Seq](https://img.shields.io/badge/Architecture-Seq2Seq-orange?style=for-the-badge)
![Attention](https://img.shields.io/badge/Mechanism-Attention-purple?style=for-the-badge)

</div>

---

# Overview

This project implements a complete **Neural Machine Translation (NMT)** system for translating **German sentences into English** using a **Sequence-to-Sequence (Seq2Seq)** architecture enhanced with an **Attention Mechanism**.

The model is built completely from scratch using PyTorch and demonstrates how modern translation systems learn contextual relationships between languages.

The project covers:
- NLP preprocessing
- Tokenization
- Vocabulary creation
- Sequence modeling
- Encoder-Decoder architecture
- Attention mechanism
- BLEU score evaluation
- Translation inference
- Attention visualization

---

# Features

German → English Translation  
Seq2Seq Architecture  
Attention Mechanism  
Bidirectional GRU Encoder  
BLEU Score Evaluation  
Teacher Forcing  
Attention Heatmap Visualization  
End-to-End NLP Pipeline  
Batch Processing with Padding  

---

#  Problem Statement

Traditional rule-based translation systems struggle with:

- Contextual understanding
- Long sentence dependencies
- Semantic relationships
- Grammatical fluency

This project solves these problems using deep learning, where:

- The encoder understands the German sentence
- The decoder generates English translations
- Attention dynamically focuses on important input words during translation

---

# Architecture

## Overall System Architecture

```text
                ┌─────────────────────────┐
                │ German Input Sentence   │
                └──────────┬──────────────┘
                           │
                           ▼
                ┌─────────────────────────┐
                │      Tokenization       │
                └──────────┬──────────────┘
                           │
                           ▼
                ┌─────────────────────────┐
                │   Vocabulary Creation   │
                └──────────┬──────────────┘
                           │
                           ▼
                ┌─────────────────────────┐
                │ Numerical Representation│
                └──────────┬──────────────┘
                           │
                           ▼
                ┌─────────────────────────┐
                │        Encoder          │
                │  Bidirectional GRU      │
                └──────────┬──────────────┘
                           │
                           ▼
                ┌─────────────────────────┐
                │   Attention Mechanism   │
                └──────────┬──────────────┘
                           │
                           ▼
                ┌─────────────────────────┐
                │         Decoder         │
                │           GRU           │
                └──────────┬──────────────┘
                           │
                           ▼
                ┌─────────────────────────┐
                │ English Translation     │
                └─────────────────────────┘
````

---

# Detailed Architecture Explanation

## 1️. Encoder

The encoder reads the German sentence and converts it into contextual hidden representations.

### Components

* Embedding Layer
* Bidirectional GRU
* Dropout Layer

### Workflow

```text
German Tokens → Embeddings → BiGRU → Hidden States
```

The encoder captures:

* Word meanings
* Context
* Sequential dependencies

---

## 2️. Attention Mechanism

The Attention mechanism helps the decoder focus on relevant words while generating translations.

Instead of compressing the entire sentence into one vector:

* Attention computes importance scores
* Generates context vectors dynamically
* Improves translation quality

### Example

German sentence:

```text
Der Hund läuft schnell
```

While generating:

* “dog” → model focuses on “Hund”
* “running” → model focuses on “läuft”

---

## 3️. Decoder

The decoder generates English words one token at a time.

### Inputs

* Previous predicted word
* Encoder hidden states
* Attention context vector

### Output

Probability distribution over English vocabulary.

---

## 4️. Seq2Seq Module

The Seq2Seq wrapper integrates:

* Encoder
* Attention
* Decoder

It controls:

* Forward propagation
* Teacher forcing
* Inference generation

---

#  Dataset

This project uses the **Multi30k Dataset**.

Dataset contains:

* German sentences (`de`)
* English translations (`en`)

Dataset split:

* Training set
* Validation set
* Test set

Dataset loaded using:

```python
datasets.load_dataset('bentrevett/multi30k')
```

---

#  Data Preprocessing Pipeline

## Step 1 — Tokenization

German and English sentences are tokenized using spaCy.

Example:

```text
"Ich liebe künstliche Intelligenz"

↓

["ich", "liebe", "künstliche", "intelligenz"]
```

---

## Step 2 — Lowercasing

All words converted to lowercase for consistency.

---

## Step 3 — Special Tokens

| Token   | Purpose           |
| ------- | ----------------- |
| `<sos>` | Start of sentence |
| `<eos>` | End of sentence   |
| `<pad>` | Padding           |
| `<unk>` | Unknown words     |

---

## Step 4 — Vocabulary Building

Vocabulary maps:

```text
Word → Index
Index → Word
```

Example:

```text
"hello" → 25
25 → "hello"
```

---

## Step 5 — Numericalization

Text converted into integer sequences.

Example:

```text
["i", "love", "ai"]

↓

[12, 45, 90]
```

---

#  Training Pipeline

The model training process includes:

1. Forward propagation
2. Loss computation
3. Backpropagation
4. Gradient clipping
5. Parameter updates

---

# Teacher Forcing

Teacher forcing improves model convergence during training.

Instead of feeding:

* predicted word

Sometimes actual target word is fed into decoder.

```python
teacher_forcing_ratio = 0.5
```

---

#  Gradient Clipping

Used to prevent exploding gradients.

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
```

---

#  Loss Function

Cross Entropy Loss:

```python
nn.CrossEntropyLoss(ignore_index=PAD_IDX)
```

---

#  Optimizer

Adam optimizer used:

```python
optim.Adam(model.parameters())
```

---

#  Hyperparameters

| Hyperparameter        | Value |
| --------------------- | ----- |
| Embedding Dimension   | 256   |
| Hidden Dimension      | 512   |
| Batch Size            | 128   |
| Epochs                | 20    |
| Dropout               | 0.5   |
| Learning Rate         | 0.001 |
| Teacher Forcing Ratio | 0.5   |

---

#  Evaluation Metric

## BLEU Score

BLEU evaluates translation quality by comparing:

* Generated translation
* Ground truth translation

Higher BLEU score indicates better translation quality.

---

#  Attention Visualization

Attention heatmaps visualize:

* Which German words the model focuses on
* During generation of English words

This improves:

* Interpretability
* Explainability
* Debugging

---

#  Example Translation

## Input (German)

```text
Ein Mann spielt Fußball.
```

## Output (English)

```text
A man is playing football.
```

---

# 💻 Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/german-english-translation.git
cd german-english-translation
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3️⃣ Download spaCy Models

```bash
python -m spacy download de_core_news_sm
python -m spacy download en_core_web_sm
```

---

## 4️⃣ Run Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
translation-german-english.ipynb
```

---

# Results

The model successfully learns:

* German sentence structure
* Contextual relationships
* Sequential dependencies
* English sentence generation

The attention mechanism significantly improves:

* Translation quality
* Long sentence handling
* Contextual alignment

---

# Author

Ashutosh Tiwari

---
