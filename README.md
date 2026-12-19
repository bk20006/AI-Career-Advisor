# 🎯 AI Career Advisor (AgenticPath AI)

An AI-powered career recommendation system for college students. Describe your interests, skills and preferences in plain English, and the app recommends the **top 3 best-fit careers** from the official **O*NET occupational database**, then lets you ask follow-up questions about any of them.

🔗 **Live Demo:** https://ai-career-advisor-zg6utnaftb95tkahb4ilow.streamlit.app/

---

## 📌 Problem Statement

Choosing a career is hard. Thousands of options, a fast-changing job market, and limited access to good counselling leave many students confused. Existing tools mostly rely on fixed questionnaires or keyword matching, and give generic recommendations with little explanation.

## 💡 Solution

This project combines **semantic search** with a **Large Language Model critic agent** in a Retrieval-Augmented Generation (RAG) pipeline:

1. The student describes their interests in free text.
2. The text is converted into an embedding with Sentence Transformers.
3. **ChromaDB** retrieves the most semantically similar careers from O*NET data.
4. **Google Gemini 2.5 Flash** acts as a *Critic Agent*, analysing the candidates and selecting the best 3.
5. The student can view full career details and ask career-specific questions, with answers grounded in O*NET data.

## ✨ Features

- Free-text interest input (no rigid questionnaires)
- Semantic career retrieval instead of keyword matching
- Intelligent ranking by a Gemini-based critic agent
- Top 3 career recommendations shown as cards
- Detailed career info: description, essential skills, software and technologies, typical tasks, education, job zone, interest codes
- Career-specific Q&A grounded in O*NET data
- Input validation and graceful error handling
- Clean, interactive Streamlit UI with custom CSS

## 🏗️ System Architecture

```
User Interests (text)
        │
        ▼
Sentence Transformer (all-MiniLM-L6-v2)  →  query embedding
        │
        ▼
ChromaDB vector search (O*NET career documents)  →  top candidate careers
        │
        ▼
Gemini 2.5 Flash "Critic Agent"  →  best 3 careers
        │
        ▼
Streamlit UI: recommendation cards · career details · career Q&A
```

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| Web framework | Streamlit |
| Vector database | ChromaDB |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| LLM | Google Gemini 2.5 Flash |
| Data source | O*NET Occupational Database |
| Data processing | pandas |
| Config / secrets | python-dotenv |
| Deployment | Streamlit Cloud |

## 📁 Project Structure

```
AI-Career-Advisor/
├── app.py               # Streamlit app (UI, retrieval, critic agent, Q&A)
├── build_database.py    # Builds the ChromaDB vector store from O*NET CSV files
├── requirements.txt
├── .env                 # GEMINI_API_KEY (not committed)
└── ...
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or higher
- A Google Gemini API key (the free tier is enough): https://ai.google.dev/

### Installation

```bash
git clone https://github.com/bk20006/AI-Career-Advisor.git
cd AI-Career-Advisor
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_api_key_here
```

### Build the database (first time only)

```bash
python build_database.py
```

### Run the app

```bash
streamlit run app.py
```

## 🧪 Testing

The project was tested at three levels: unit tests (embedding, retrieval, critic-agent response parsing, input validation), integration tests (input → retrieval → critic → display → Q&A), and system tests with varied real-world queries. All documented test cases passed. Typical response time is **3–7 seconds**.

### Example queries

| Interest | Recommended career |
|---|---|
| "I like coding, AI and building smart applications" | AI Engineer |
| "I enjoy working with data, statistics and finding patterns" | Data Scientist |
| "I'm interested in cloud, servers and deploying applications" | Cloud Engineer |
| "I like cybersecurity, ethical hacking and protecting systems" | Cybersecurity Engineer |

## ⚠️ Limitations

- Depends on the external Gemini API
- Limited to careers in the O*NET database
- No user accounts or recommendation history yet
- English input only

## 🔮 Future Enhancements

- Multi-agent analysis (profile evaluation and skill-gap assessment)
- Personalised learning roadmaps and resources
- User authentication and history
- Resume analysis
- Multi-language support
- Mobile app
- Local job-market trends

## 👥 Team

Developed as a B.Tech mini project at the Department of Computer Science and Engineering, **Geethanjali College of Engineering and Technology (Autonomous)**, affiliated to JNTUH.

- A. Divyesh (23R11A0502)
- S. Bharath Kalyan (23R11A0535)
- B. Abhijeeth (23R11A0508)

**Guide:** Mr. A. Srinivasa Rao, Assistant Professor, CSE

## 📚 References

- [O*NET OnLine](https://www.onetonline.org/)
- Reimers & Gurevych (2019), *Sentence-BERT*
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- [ChromaDB](https://docs.trychroma.com/) · [Streamlit](https://docs.streamlit.io/) · [Gemini API](https://ai.google.dev/docs)
