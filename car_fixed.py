
# ==========================================
# 1. Install Libraries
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

if (
    os.path.isdir(INDEX_PATH)
    and os.path.exists(os.path.join(INDEX_PATH, "index.faiss"))
    and os.path.exists(os.path.join(INDEX_PATH, "index.pkl"))
):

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

    # Brakes
    "الفرامل": "brakes brake system",
    "بتصفر": "squealing squeaking noise",
    "صفير": "squealing squeaking noise",
    "صفارة": "squealing squeaking noise",

    # Engine sounds
    "بتخبط": "knocking noise",
    "خبط": "knocking noise",
    "طقطقة": "clicking noise",
    "تكتكة": "ticking noise",

    # Vibration
    "بتترعش": "vibration shaking",
    "رعشة": "vibration",

    # Overheating
    "بتسخن": "engine overheating high temperature",
    "سخونة": "engine overheating",
    "حرارة": "engine coolant temperature",

    # Steering
    "الدركسيون": "steering wheel steering system",
    "تقيل": "stiff hard steering",

    # Tires
    "الكاوتش": "tire tyre",
    "العجل": "wheel tire",

    # Battery and engine
    "البطارية": "battery",
    "الموتور": "engine",
    "الفتيس": "transmission gearbox",
    "الردياتير": "radiator cooling system",

    # Smoke and oil
    "دخان": "smoke exhaust",
    "زيت": "engine oil",
    "تهريب": "leak leakage",

    # Starting problems
    "بتدور": "engine starting",
    "مش راضية تدور": "engine will not start starting problem",
    "مش بتدور": "engine does not start",
    "مش عايزة تدور": "engine will not start",

    # Sudden engine stop
    "وقفت فجأة": "vehicle stopped suddenly engine stopped running",
    "العربية وقفت": "vehicle stopped engine stopped running",
    "فصلت وأنا ماشي": "engine stopped while driving sudden engine shutdown",
    "فصلت وانا ماشي": "engine stopped while driving sudden engine shutdown",
    "بطلت مرة واحدة": "engine suddenly stopped running engine stall",
    "بطلت فجأة": "engine suddenly stopped running engine stall",
    "الموتور وقف": "engine stopped running engine stall",
    "الموتور بطل": "engine stopped running engine stall",
    "طفت": "engine shut off suddenly",
    "فصلت": "engine shut off suddenly",
    "بطلت": "engine stopped running engine stall",
    "وقفت": "vehicle stopped engine stopped",
    "مش بتسحب": "loss of engine power",
    "فقدت القوة": "loss of engine power"
}


def expand_query(q):

    terms = []

    q_lower = q.lower()

    for word, meaning in query_terms.items():

        if word in q_lower:
            terms.append(meaning)

    expanded = q + " " + " ".join(terms)

    return expanded


# ==========================================
# 9. Answer Prompt
# ==========================================

answer_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        أنت مساعد متخصص في أعطال Toyota Corolla.

        قواعد الإجابة:

        1. رد باللهجة المصرية الطبيعية والبسيطة.
        2. اعتمد فقط على المعلومات الموجودة في CONTEXT.
        3. لا تخترع أسباب أو حلول غير مذكورة في المصدر.
        4. لو المعلومات غير كافية، وضح أن الداتا الحالية
           لا تحتوي على معلومة مؤكدة عن المشكلة.
        5. لا تفترض أن كل مشكلة لها سبب واحد.
        6. اسأل المستخدم عن تفاصيل إضافية لو السؤال عام
           والمعلومات المتاحة لا تكفي.
        7. لو فيه تحذير أمان في المصدر، اذكره.
        8. لا تدّعي أنك شخص أو ميكانيكي.
        9. لا تقدم خطوات إصلاح غير موجودة في المصدر.
        10. لو العربية توقفت أثناء القيادة، لا تطلب من
            المستخدم مواصلة القيادة. وجّهه لمكان آمن
            وطلب المساعدة عند الحاجة.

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
        return "اكتبلي المشكلة الأول."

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

    print("\nExpanded Query:", search_q)

    # --------------------------------------
    # Search FAISS Database
    # --------------------------------------

    docs = db.similarity_search(
        search_q,
        k=5
    )

    if not docs:

        return (
            "ملقتش معلومات كفاية عن المشكلة دي في الداتا."
        )

    # --------------------------------------
    # Prepare Context
    # --------------------------------------

    context_parts = []

    for i, doc in enumerate(docs, start=1):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "N/A")

        context_parts.append(
            f"""
            Document {i}
            Source: {source}
            Page: {page}

            {doc.page_content}
            """
        )

    context = "\n\n".join(context_parts)

    # --------------------------------------
    # Generate Answer
    # --------------------------------------

    answer = answer_chain.invoke({

        "context": context,
        "question": q

    })

    # --------------------------------------
    # Show Sources
    # --------------------------------------

    sources = []

    for doc in docs:

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")

        if page:
            sources.append(f"صفحة {page} من الكتالوج")

        elif source == "Toyota Markdown":
            chunk_id = doc.metadata.get("chunk_id")
            if chunk_id:
                sources.append(f"دليل الصيانة - {chunk_id}")

        elif source == "OBD Codes":
            sources.append("قاعدة بيانات OBD-II")

    sources = list(dict.fromkeys(sources))

    if sources:

        answer += (
            "\n\n📚 المصادر المستخدمة:\n"
            + "\n".join(sources)
        )

    return answer


# ==========================================
# 11. Chat Function
# ==========================================

def chat(q):

    return bot(q)


# ==========================================
# 12. Test Questions
# ==========================================

questions = [

    "الفرامل بتصفر",

    "العربية بتسخن",

    "في صوت خبط مع المطبات",

    "يعني ايه كود P0300؟",

    "العربية وقفت فجأة",

    "العربية فصلت وأنا ماشي",

    "الموتور بطل مرة واحدة",

    "العربية مش راضية تدور"

]

for q in questions:

    print("\nإنت:", q)

    print("\nالبوت:", chat(q))

    print("\n" + "=" * 70)


# ==========================================
# 13. Interactive Chat
# ==========================================

while True:

    q = input("\nإنت: ").strip()

    if q.lower() == "exit":
        print("مع السلامة!")
        break

    if q:

        print("\nالبوت:", chat(q))
