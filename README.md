# TF-IDF Document Search System using NLP

A full-stack NLP-based document search application that helps users find relevant documents based on their search queries. The system uses **TF-IDF (Term Frequency–Inverse Document Frequency)** and **Cosine Similarity** to rank documents according to their relevance to the user's input.

The application allows users to search across a collection of news documents, view ranked search results, explore text preprocessing, and understand how the NLP-based document retrieval system works.

## Features

- Search documents using keywords or natural language queries.
- Upload and manage text documents.
- Support for TXT, PDF, and DOCX document formats (if enabled).
- Perform text preprocessing using NLP techniques.
- Remove punctuation, numbers, and stopwords.
- Tokenization and lemmatization.
- Generate TF-IDF vectors for documents.
- Calculate document relevance using Cosine Similarity.
- Display search results in ranked order.
- View document name, category, similarity score, and text preview.
- Explore the NLP preprocessing pipeline.
- View document collection statistics.
- Display the most relevant documents for a given query.

## Tech Stack

**Frontend / User Interface:**
- Streamlit
- Python

**Backend / Processing:**
- Python
- NLP (Natural Language Processing)

**Machine Learning / Information Retrieval:**
- TF-IDF Vectorization
- Cosine Similarity
- Scikit-learn

**Libraries:**
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Streamlit

## Project Structure

```text
TF-IDF-Document-Search-System/
│
├── app.py
├── TF-IDF_Analysis.ipynb
├── requirements.txt
├── README.md
│
├── bbc/
│   ├── business/
│   ├── entertainment/
│   ├── politics/
│   ├── sport/
│   └── tech/
│
├── data/
│   ├── documents/
│   └── history.json
│
├── models/
│
└── ...
```

## Prerequisites

Make sure the following tools are installed:

- Python 3.10 or above
- VS Code
- pip
- Jupyter Notebook

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

Navigate to the project folder:

```bash
cd TF-IDF-Document-Search-System
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLP Resources

Open Python and run:

```python
import nltk

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
```

### 5. Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

Default local URL:

```text
http://localhost:8501
```

## NLP Processing Pipeline

The system follows these steps to retrieve relevant documents:

1. **Document Collection:** Collect news documents from the BBC News dataset.
2. **Text Cleaning:** Remove unnecessary punctuation, numbers, and special characters.
3. **Tokenization:** Split text into individual words or tokens.
4. **Stopword Removal:** Remove commonly used words that do not contribute much to search relevance.
5. **Lemmatization:** Convert words into their base forms.
6. **TF-IDF Vectorization:** Convert the cleaned documents into numerical vectors.
7. **Cosine Similarity:** Compare the search query with document vectors.
8. **Document Ranking:** Sort documents based on their similarity scores.
9. **Search Results:** Display the most relevant documents to the user.

## TF-IDF Algorithm

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It measures the importance of a word in a document compared with the entire document collection.

**1. Term Frequency (TF)**

Measures how frequently a term appears in a document.

**2. Inverse Document Frequency (IDF)**

Measures how important a term is across the entire collection of documents.

**3. TF-IDF Formula**

```text
TF-IDF = TF × IDF
```

## Cosine Similarity

Cosine Similarity measures the similarity between the search query and the documents.

```text
Cosine Similarity =
(A · B) / (||A|| × ||B||)
```

A higher similarity score indicates that the document is more relevant to the search query.

## Dataset

**BBC News Dataset**

The project uses the BBC News dataset, which contains news articles from different categories.

Supported categories include:

- Business
- Entertainment
- Politics
- Sport
- Tech

The dataset is used to build the document collection and demonstrate information retrieval using NLP techniques.

## Expected Output

When a user enters a search query, the system:

- Processes the input query.
- Converts it into a TF-IDF vector.
- Calculates similarity scores against available documents.
- Ranks documents based on relevance.
- Displays the most relevant search results.

Each search result can include:

- Document Name
- Document Category
- Similarity Score
- Document Preview
- Full Document Content

## Applications

- News article retrieval
- Digital libraries
- Document management systems
- Research paper search
- Information retrieval systems
- Content discovery platforms

## Future Enhancements

- Add support for more document formats.
- Implement advanced NLP techniques.
- Improve search accuracy using semantic search.
- Add user authentication.
- Support larger document collections.
- Add document upload and deletion management.
- Improve the user interface and search experience.

## Conclusion

The TF-IDF Document Search System demonstrates how Natural Language Processing and Information Retrieval techniques can be used to search and retrieve relevant documents efficiently.

By combining text preprocessing, TF-IDF vectorization, and Cosine Similarity, the system provides a simple and effective way to identify relevant documents based on user search queries.
