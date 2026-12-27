# 🚀 [Tips Hindawi](https://www.tipshindawi.com/) Challenge (June–July) 2026

> 🏆 This repository is my official submission for the [ **Tips Hindawi** ](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

## 👤 Participant

| Field            | Value                                |
| ---------------- | ------------------------------------ |
| Full Name        |  Alzahraa Mohamed Aldeeb              |
| Project Name     | Corolla Fault Assistant (RAG Chatbot) |
| GitHub Username  |  zahraaeldeeb                         |
| Challenge Batch  | June–July 2026                       |
| Training Program | Large Language Models (LLMs) Program |
| Organization     | [**Edrak for Ai**](https://edrak4ai.com/en)                         |

---

# 📖 Project Overview

An Egyptian Arabic RAG chatbot for Toyota Corolla faults, built with LangChain and Qwen. It answers from three sources: a fault guide, an OBD-II codes CSV and the owner's manual PDF.

---

# ✨ Features

* Exact-match lookup for OBD-II fault codes
* Semantic search over the fault guide, with the answer taken from the guide text
* Usage questions answered from the owner's manual, with page numbers
* Off-topic question filter (keywords + few-shot LLM check)
* Fixed, hand-written safety steps for overheating and tire changes

---

# 🛠️ Technologies Used

* Python, Google Colab (GPU)
* LangChain (prompts, output parsers, text splitter)
* Qwen2.5-7B-Instruct (4-bit) and Qwen3-Embedding-0.6B via Hugging Face
* FAISS, pypdf, Pydantic

---

# ⚙️ Installation

1. Open `car.ipynb` in Google Colab and select a GPU runtime.
2. Upload these files to `/content`: `corolla_rag.md`, `obd2-codes.csv`, `OM12F00U.pdf` (Toyota Corolla owner's manual, not included in this repository).
3. Run all cells (dependencies are installed by the notebook).

---

# 🚀 Usage

Type a question in the last cell's chat loop, and `exit` to stop. Examples:

* `الفرامل بتصفر`
* `يعني ايه كود P0300؟`
* `ازاي اغير الكاوتش`

---

# 📸 Demo

```
إنت: لمبة الزيت نورت
العنوان: تويوتا كورولا - لمبة ضغط الزيت منورة
الأعراض: لمبة حمراء على شكل بزبوز
الأسباب المحتملة: نقص زيت، طلمبة زيت، حساس
التصرف والحل: اطفي الموتور فوراً ومتشغلوش قبل الفحص
درجة الخطورة: عالية - متأجلش
```

---

# 📈 Results

A working prototype that handles fault symptoms, fault codes and off-topic questions in manual tests. It has not been formally evaluated, and answers generated from the manual can be wrong. It does not replace a mechanic.

---

# 🔮 Future Improvements

* Evaluate retrieval and answers on a test question set
* Replace keyword rules with a stronger classifier
* Add a web interface

---

# 📚 About the Challenge

This project was developed as part of the [**Tips Hindawi**](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

[Tips Hindawi](https://www.tipshindawi.com/) is the internships department of [**Edrak for Ai**](https://edrak4ai.com/en), and the challenge encourages participants to build real-world projects, apply practical skills, and showcase their work through GitHub.

For more information about the challenge, training programs, and upcoming batches, visit the official [Tips Hindawi](https://www.tipshindawi.com/) website.

---

# 📄 License

This project is shared for educational and portfolio purposes.
