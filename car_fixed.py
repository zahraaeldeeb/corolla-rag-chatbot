
# -*- coding: utf-8 -*-

# ==========================================
# 1. Install Libraries (Run once in Colab)
# ==========================================

!pip install -q langchain-core langchain-text-splitters pypdf
!pip install -q -U langchain-community langchain-huggingface transformers accelerate sentence-transformers faiss-cpu
!pip install -q -U "bitsandbytes>=0.46.1"


# ==========================================
# 2. Imports
# ==========================================

import os
import csv
import re
import torch

from pypdf import PdfReader
from transformers import BitsAndBytesConfig

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_huggingface import (
    HuggingFaceEmbeddings,
    ChatHuggingFace,
    HuggingFacePipeline
)


# ==========================================
# 3. File Paths
# ==========================================

PDF_PATH = "/content/OM12F00U.pdf"
CSV_PATH = "/content/obd2-codes.csv"
MD_PATH = "/content/corolla_rag.md"

INDEX_PATH = "/content/corolla_faiss_index"

for path in [PDF_PATH, CSV_PATH, MD_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")


# ==========================================
# 4. Load Embedding Model
# ==========================================

print("Loading Embedding Model...")

embeddings = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B"
)


# ==========================================
# 5. Prepare Documents and FAISS
# ==========================================

if os.path.exists(INDEX_PATH):

    print("Loading saved FAISS database...")

    db = FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    print("Preparing database for the first time...")

    all_docs = []

    # --------------------------------------
    # Markdown Data
    # --------------------------------------

    with open(MD_PATH, encoding="utf-8") as f:
        text = f.read()

    md_chunks = re.findall(
        r"### CHUNK_START id=(COR-\d+)\n(.*?)\n### CHUNK_END id=\1",
        text,
        re.S
    )

    md_docs = [
        Document(
            page_content=body.strip(),
            metadata={
                "source": "Toyota Markdown",
                "chunk_id": chunk_id
            }
        )
        for chunk_id, body in md_chunks
        if body.strip()
    ]

    all_docs.extend(md_docs)

    # --------------------------------------
    # OBD CSV Data
    # --------------------------------------

    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    csv_docs = []

    for row in rows:

        content = "\n".join(
            f"{key}: {value}"
            for key, value in row.items()
        )

        csv_docs.append(
            Document(
                page_content=content,
                metadata={"source": "OBD Codes"}
            )
        )

    all_docs.extend(csv_docs)

    # --------------------------------------
    # Toyota PDF Data
    # --------------------------------------

    print("Reading Toyota Manual...")

    reader = PdfReader(PDF_PATH)

    pdf_docs = []

    for page_number, page in enumerate(reader.pages, start=1):

        content = page.extract_text() or ""

        if len(content.strip()) > 100:

            pdf_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "Toyota Manual",
                        "page": page_number
                    }
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    pdf_chunks = splitter.split_documents(pdf_docs)

    all_docs.extend(pdf_chunks)

    print(f"Total documents: {len(all_docs)}")

    print("Building FAISS database...")

    db = FAISS.from_documents(
        all_docs,
        embeddings
    )

    db.save_local(INDEX_PATH)

    print("FAISS database saved successfully!")


# ==========================================
# 6. Prepare OBD Codes
# ==========================================

codes = {}

with open(CSV_PATH, encoding="utf-8-sig") as f:

    rows = list(csv.DictReader(f))

    for row in rows:

        normalized = {
            str(k).strip().lower(): v
            for k, v in row.items()
        }

        code = str(
            normalized.get("code", "")
        ).strip().upper()

        if re.fullmatch(r"[PBCU][0-9A-F]{4}", code):

            codes[code] = "\n".join(
                f"{k}: {v}"
                for k, v in row.items()
            )


# ==========================================
# 7. Load Qwen LLM
# ==========================================

print("Loading Qwen LLM...")

quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)

pipe = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    model_kwargs={
        "quantization_config": quant,
        "device_map": "auto"
    },
    pipeline_kwargs={
        "max_new_tokens": 400,
        "do_sample": False,
        "repetition_penalty": 1.1,
        "return_full_text": False
    }
)

llm = ChatHuggingFace(llm=pipe)


# ==========================================
# 8. Egyptian Arabic Query Expansion
# ==========================================

query_terms = {

    "الفرامل": "brakes brake system",
    "بتصفر": "squealing squeaking noise",
    "صفير": "squealing squeaking noise",
    "صفارة": "squealing squeaking noise",

    "بتخبط": "knocking noise",
    "خبط": "knocking noise",
    "طقطقة": "clicking noise",
    "تكتكة": "ticking noise",

    "بتترعش": "vibration shaking",
    "رعشة": "vibration",

    "بتسخن": "engine overheating high temperature",
    "سخونة": "engine overheating",
    "حرارة": "engine coolant temperature",

    "الدركسيون": "steering wheel steering system",
    "تقيل": "stiff hard steering",

    "الكاوتش": "tire tyre",
    "العجل": "wheel tire",

    "البطارية": "battery",
    "الموتور": "engine",
    "الفتيس": "transmission gearbox",
    "الردياتير": "radiator cooling system",

    "دخان": "smoke exhaust",
    "زيت": "engine oil",
    "تهريب": "leak leakage",

    "بتطفي": "engine stalling",
    "بتدور": "engine starting",
    "بتسحب": "acceleration power loss"
}


def expand_query(q):

    terms = []

    for word, meaning in query_terms.items():

        if word in q:
            terms.append(meaning)

    return q + " " + " ".join(terms)


# ==========================================
# 9. Answer Prompt
# ==========================================

answer_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        أنت مساعد متخصص في أعطال Toyota Corolla.

        قواعد الإجابة:

        - رد باللهجة المصرية الطبيعية.
        - اعتمد فقط على المعلومات الموجودة في CONTEXT.
        - لا تخترع أسباب أو حلول غير مذكورة في المصدر.
        - لو المعلومات غير كافية، قل إن الكتالوج لا يوضح السبب.
        - اشرح للمستخدم ببساطة وباختصار.
        - لو فيه تحذير أمان في المصدر، اذكره.
        - لا تدّعي أنك شخص أو ميكانيكي.

        CONTEXT:
        {context}
        """
    ),

    ("human", "{question}")

])

answer_chain = answer_prompt | llm | StrOutputParser()


# ==========================================
# 10. Main Bot Function
# ==========================================

def bot(q):

    q = q.strip()

    if not q:
        return "اكتبلي المشكلة الأول يا ريس."

    # --------------------------------------
    # Direct OBD Code Search
    # --------------------------------------

    found_codes = [

        code for code in re.findall(
            r"\b[PBCU][0-9A-F]{4}\b",
            q.upper()
        )

        if code in codes
    ]

    if found_codes:

        return "\n\n".join(
            codes[code]
            for code in found_codes
        )

    # --------------------------------------
    # Expand Egyptian Arabic Query
    # --------------------------------------

    search_q = expand_query(q)

    # --------------------------------------
    # Search All Sources
    # --------------------------------------

    docs = db.similarity_search(
        search_q,
        k=5
    )

    if not docs:

        return (
            "ملقتش معلومات كفاية عن المشكلة دي في الداتا."
        )

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    # --------------------------------------
    # Generate Egyptian Arabic Answer
    # --------------------------------------

    answer = answer_chain.invoke({

        "context": context,
        "question": q

    })

    # --------------------------------------
    # Show Manual Pages
    # --------------------------------------

    pages = sorted({

        doc.metadata["page"]

        for doc in docs

        if "page" in doc.metadata

    })

    if pages:

        answer += (
            f"\n\n📖 صفحات الكتالوج: {pages}"
        )

    return answer


# ==========================================
# 11. Chat Function
# ==========================================

tire_steps = """
تغيير الكاوتش:

1. اركن على أرض مستوية، شد فرامل اليد، حط على P، واطفي الموتور.
2. حط سنادة عند العجلة المقابلة.
3. فك الصواميل سنة والعربية على الأرض.
4. ارفع من نقطة الكوريك المحددة في الكتالوج، ومتدخلش تحت العربية.
5. غيّر العجلة واربط الصواميل بالإيد.
6. نزّل العربية واربط الصواميل بشكل متقاطع.

📖 راجع الكتالوج صفحات 519 لـ 522 قبل ما تبدأ.
"""


def chat(q):

    if (
        "كاوتش" in q
        and any(
            word in q
            for word in ["اغير", "أغير", "تغيير"]
        )
    ):

        return tire_steps

    return bot(q)


# ==========================================
# 12. Test Questions
# ==========================================

questions = [

    "الفرامل بتصفر",

    "العربية بتسخن",

    "في صوت خبط مع المطبات",

    "يعني ايه كود P0300؟",

    "ازاي اعمل كشري؟"

]

for q in questions:

    print("إنت:", q)

    print(chat(q))

    print("-" * 60)


# ==========================================
# 13. Interactive Chat
# ==========================================

while True:

    q = input("\nإنت: ").strip()

    if q.lower() == "exit":
        break

    if q:

        print("\nالبوت:", chat(q))
