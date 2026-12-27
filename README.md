# Legal Contract Risk Analyzer

An NLP-based web application for analyzing legal contracts, classifying contract clauses, and identifying potential risk indicators using Machine Learning and Generative AI.

## 1. Project Overview

The Legal Contract Risk Analyzer helps users review legal contract clauses by combining Natural Language Processing (NLP), Machine Learning, and Gemini AI.

The system extracts clauses from uploaded PDF contracts, classifies them into legal categories, and provides preliminary risk indicators with explanations and recommendations.

The application supports both English and Arabic interfaces and generates downloadable PDF reports.

## 2. Project Objectives

- Extract text from uploaded PDF contracts.
- Automatically divide contract text into individual clauses.
- Classify clauses into legal categories.
- Apply NLP preprocessing techniques.
- Identify potential risk indicators.
- Provide AI-generated explanations and recommendations.
- Generate downloadable reports in PDF and JSON formats.
- Support English and Arabic reporting.

## 3. Dataset

The project uses the **Contract Understanding Atticus Dataset (CUAD)**.

Dataset characteristics:
- 510 legal contracts.
- 41 legal clause categories.
- 13,794 processed clause samples used in the final dataset.

The dataset provides labeled contract clauses for training and evaluating the clause classification models.

## 4. NLP Preprocessing

The preprocessing pipeline uses spaCy and includes:

- Unicode normalization.
- Tokenization.
- Part-of-Speech (POS) tagging.
- Stopword removal with legal-word preservation.
- Lemmatization.
- Named Entity Recognition (NER).
- Legal pattern matching using spaCy Matcher.

Special attention is given to legal expressions such as "shall", "must", "not", "unless", and "without", because they can change the meaning of legal clauses.

## 5. Machine Learning Models

Two main approaches were selected for the final model comparison.

### TF-IDF V2 + Logistic Regression

- Uses TF-IDF word and bigram features.
- Applies Logistic Regression for classification.
- Uses balanced class weights.
- Achieved 75.08% accuracy.

### Sentence-BERT + Logistic Regression

- Uses Sentence-BERT to generate semantic text embeddings.
- Applies Logistic Regression for classification.
- Achieved 70.72% accuracy.

### Model Evaluation

| Metric | TF-IDF V2 | Sentence-BERT |
|---|---:|---:|
| Accuracy | 75.08% | 70.72% |
| Macro F1 | 66.59% | 50.08% |
| Weighted F1 | 74.66% | 68.09% |

TF-IDF V2 achieved better results across the three reported evaluation metrics and was selected as the primary classification model.

## 6. Gemini AI Integration

Gemini AI provides additional functionality:

- English-to-Arabic translation.
- Arabic-to-English translation.
- Preliminary risk analysis.
- Risk explanations.
- Recommendations.
- Identification of missing contract context.

**Important:** Gemini risk analysis is a preliminary generative AI review. It is not a separately trained or validated risk classification model, and its output should not be considered legal advice.

## 7. Web Application Features

The Streamlit application provides:

- PDF contract upload.
- Text extraction and clause segmentation.
- Legal clause classification.
- Top-three category predictions.
- NLP preprocessing details.
- Gemini preliminary risk analysis.
- English and Arabic reporting.
- PDF and JSON report downloads.

## 8. Technologies Used

- Python
- Streamlit
- spaCy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Sentence-BERT
- Google Gemini API
- PyPDF2
- FPDF2
- Pandas
- Joblib

## 9. Installation and Usage

### Step 1: Clone the repository

```bash
git clone https://github.com/bnysym865-cmyk/Legal-Contract-Risk-Analyzer-nlp.git
cd Legal-Contract-Risk-Analyzer-nlp
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install the spaCy language model

```bash
python -m spacy download en_core_web_sm
```

### Step 5: Configure the Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your own API key.

Never upload your `.env` file or expose your API key publicly.

### Step 6: Run the application

```bash
python -m streamlit run app.py
```

## 10. Limitations

- Classification performance depends on the quality and coverage of the training dataset.
- CUAD provides clause category labels, not validated risk labels.
- Gemini risk analysis is preliminary and may require human legal review.
- Scanned PDFs may require OCR before their text can be extracted.

## 11. Future Work

- Improve clause classification performance.
- Add OCR support for scanned contracts.
- Expand the supported legal datasets.
- Improve risk analysis and validation.
- Add more detailed contract comparison features.

## 12. Team Members

- Mohammad Ali Nauf Bani Saeed
- Mohammad Moayad Abdulrahman Ouda
- Yaqout Yaqoub Hassan Yaqoub
- Hamza Daher Mustafa Al-Aadi

---

**Project:** Legal Contract Risk Analyzer  
**Field:** Natural Language Processing (NLP) and Machine Learning  
**Application Framework:** Streamlit
