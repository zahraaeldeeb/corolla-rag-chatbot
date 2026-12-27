
# ==========================================
# 1. INSTALL
# ==========================================

!pip install -q langchain-core langchain-text-splitters pypdf
!pip install -q -U langchain-community langchain-huggingface transformers accelerate sentence-transformers faiss-cpu
!pip install -q -U "bitsandbytes>=0.46.1"


# ==========================================
# 2. IMPORTS
# ==========================================

import os
import re
import csv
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
# 3. FILE PATHS
# ==========================================

PDF_PATH = "/content/OM12F00U.pdf"
CSV_PATH = "/content/obd2-codes.csv"
MD_PATH = "/content/corolla_rag.md"

INDEX_PATH = "/content/corolla_faiss_index"

for path in [PDF_PATH, CSV_PATH, MD_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")


# ==========================================
# 4. EMBEDDINGS
# ==========================================

print("Loading embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B"
)


# ==========================================
# 5. LOAD / BUILD DATABASE
# ==========================================

index_exists = (
    os.path.isdir(INDEX_PATH)
    and os.path.exists(os.path.join(INDEX_PATH, "index.faiss"))
    and os.path.exists(os.path.join(INDEX_PATH, "index.pkl"))
)

if index_exists:

    print("Loading existing FAISS index...")

    db = FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    print("Building database...")

    all_docs = []

    # Markdown
    with open(MD_PATH, "r", encoding="utf-8") as f:
        md_text = f.read()

    md_chunks = re.findall(
        r"### CHUNK_START id=(COR-\d+)\n(.*?)\n### CHUNK_END id=\1",
        md_text,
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

    # CSV
    with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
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

    # PDF
    print("Reading Toyota manual...")

    reader = PdfReader(PDF_PATH)

    pdf_docs = []

    for page_num, page in enumerate(reader.pages, start=1):

        content = page.extract_text() or ""

        if content.strip():

            pdf_docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "Toyota Manual",
                        "page": page_num
                    }
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=120
    )

    pdf_chunks = splitter.split_documents(pdf_docs)

    all_docs.extend(pdf_chunks)

    print("Total documents:", len(all_docs))
    print("Creating FAISS index...")

    db = FAISS.from_documents(
        all_docs,
        embeddings
    )

    db.save_local(INDEX_PATH)

    print("Database saved!")


# ==========================================
# 6. LOAD OBD CODES
# ==========================================

codes = {}

with open(CSV_PATH, "r", encoding="utf-8-sig") as f:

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
# 7. LOAD LLM
# ==========================================

print("Loading Qwen...")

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
        "max_new_tokens": 180,
        "do_sample": False,
        "repetition_penalty": 1.1,
        "return_full_text": False
    }
)

llm = ChatHuggingFace(llm=pipe)

print("Bot is ready!")


# ==========================================
# 8. EGYPTIAN ARABIC DICTIONARY
# ==========================================

query_terms = {

    # Engine stopped
    "وقفت فجأة": "engine stopped suddenly engine stall vehicle stopped while driving",
    "العربية وقفت": "vehicle stopped suddenly engine stopped running",
    "فصلت وأنا ماشي": "engine stopped while driving sudden engine shutdown",
    "فصلت وانا ماشي": "engine stopped while driving sudden engine shutdown",
    "بطلت مرة واحدة": "engine suddenly stopped running engine stall",
    "بطلت فجأة": "engine suddenly stopped running engine stall",
    "الموتور وقف": "engine stopped running engine stall",
    "الموتور بطل": "engine stopped running engine stall",
    "مش راضية تدور": "engine will not start starting problem",
    "مش عايزة تدور": "engine will not start",
    "مش بتدور": "engine does not start",
    "مش بتسحب": "loss of engine power",
    "بتطفي": "engine stalling engine shuts off",
    "طفت": "engine shut off suddenly",
    "فصلت": "engine shut off suddenly",
    "بطلت": "engine stopped running engine stall",

    # Brakes
    "الفرامل": "brakes brake system",
    "بتصفر": "brake squealing squeaking noise",
    "صفير": "brake squealing noise",
    "صفارة": "brake squealing noise",
    "بتزيق": "brake squeaking noise",

    # Engine
    "الموتور": "engine",
    "بتخبط": "engine knocking noise",
    "خبط": "knocking noise",
    "طقطقة": "clicking noise",
    "تكتكة": "ticking noise",
    "بتترعش": "engine vibration shaking",
    "رعشة": "vibration shaking",

    # Cooling
    "بتسخن": "engine overheating high temperature",
    "سخونة": "engine overheating",
    "حرارة": "engine coolant temperature",
    "الردياتير": "radiator cooling system",
    "مياه": "coolant fluid level",

    # Steering and tires
    "الدركسيون": "steering wheel steering system",
    "تقيل": "stiff hard steering",
    "الكاوتش": "tire tyre",
    "العجل": "wheel tire",

    # Other
    "البطارية": "battery",
    "الفتيس": "transmission gearbox",
    "دخان": "smoke exhaust",
    "زيت": "engine oil",
    "تهريب": "leak leakage"
}


def expand_query(question):

    q = question.lower()

    expanded_terms = []

    for arabic, english in query_terms.items():

        if arabic in q:
            expanded_terms.append(english)

    return question + " " + " ".join(expanded_terms)


# ==========================================
# 9. RETRIEVAL FUNCTION
# ==========================================

def retrieve_documents(question):

    expanded = expand_query(question)

    # Search using original and expanded questions
    search_queries = [
        question,
        expanded
    ]

    # Remove duplicate queries
    search_queries = list(dict.fromkeys(search_queries))

    results = {}

    for query in search_queries:

        found = db.similarity_search_with_score(
            query,
            k=6
        )

        for doc, score in found:

            key = (
                doc.page_content[:250],
                doc.metadata.get("source"),
                doc.metadata.get("page")
            )

            if key not in results or score < results[key][1]:

                results[key] = (doc, score)

    # Lower FAISS distance is better
    ranked = sorted(
        results.values(),
        key=lambda x: x[1]
    )

    return expanded, ranked[:5]


# ==========================================
# 10. ANSWER PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
أنت مساعد متخصص في أعطال Toyota Corolla.

اتبع القواعد التالية:

1. تحدث باللهجة المصرية الطبيعية.
2. افهم المعنى حتى لو المستخدم كتب بالعامية.
3. لا تشترط تطابق كلمات السؤال مع كلمات الدليل.
4. استخدم كل المعلومات المرتبطة بالمشكلة في CONTEXT.
5. اشرح المعلومة بشكل مباشر وبسيط.
6. لا تخترع أسباب أو حلول أو أرقام.
7. لو السياق فيه معلومة عن المشكلة، استخدمها.
8. لو السياق لا يحتوي على معلومة كافية، قل ذلك بوضوح.
9. لو السؤال عام، اسأل عن تفاصيل تساعد في تحديد المشكلة.
10. لو العربية توقفت أثناء القيادة، انصح السائق بالتوقف
    في مكان آمن وطلب المساعدة عند الحاجة.

لا تكرر عبارة "لا توجد معلومات" إذا كان السياق يحتوي
على معلومة مرتبطة بالسؤال حتى لو كانت بصياغة مختلفة.

CONTEXT:
{context}
"""
    ),

    ("human", "{question}")

])

answer_chain = prompt | llm | StrOutputParser()


# ==========================================
# 11. MAIN BOT
# ==========================================

def bot(question):

    question = question.strip()

    if not question:
        return "اكتبلي المشكلة الأول."

    # Direct OBD lookup
    found_codes = re.findall(
        r"\b[PBCU][0-9A-F]{4}\b",
        question.upper()
    )

    for code in found_codes:

        if code in codes:

            return (
                "معلومات الكود من قاعدة بيانات OBD:\n\n"
                + codes[code]
            )

    # Retrieval
    expanded, results = retrieve_documents(question)

    print("\n===== EXPANDED QUERY =====")
    print(expanded)

    print("\n===== RETRIEVED DOCUMENTS =====")

    if not results:
        return "ملقتش مستندات مرتبطة بالسؤال في قاعدة البيانات."

    context_parts = []

    sources = []

    for i, (doc, score) in enumerate(results, 1):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page")

        print(f"\nDocument {i}")
        print("Score:", round(float(score), 4))
        print("Source:", source)
        print("Page:", page)
        print(doc.page_content[:900])
        print("-" * 50)

        context_parts.append(
            f"""
            Source: {source}
            Page: {page}

            {doc.page_content}
            """
        )

        if page:
            sources.append(f"صفحة {page} من الكتالوج")

        elif source == "Toyota Markdown":
            chunk_id = doc.metadata.get("chunk_id")
            if chunk_id:
                sources.append(f"دليل الصيانة {chunk_id}")

        elif source == "OBD Codes":
            sources.append("قاعدة بيانات OBD-II")

    context = "\n\n".join(context_parts)

    # Generate answer
    answer = answer_chain.invoke({

        "context": context,
        "question": question

    })

    sources = list(dict.fromkeys(sources))

    if sources:

        answer += (
            "\n\n📚 المصادر:\n"
            + "\n".join(sources)
        )

    return answer


# ==========================================
# 12. CHAT
# ==========================================

def chat(question):
    return bot(question)


# ==========================================
# 13. TEST
# ==========================================

test_questions = [

    "الفرامل بتصفر",
    "العربية بتسخن",
    "العربية وقفت فجأة",
    "العربية فصلت وأنا ماشي",
    "الموتور بطل مرة واحدة",
    "العربية مش راضية تدور",
    "يعني ايه كود P0300؟"

]

for question in test_questions:

    print("\n\nUSER:", question)

    response = chat(question)

    print("\nBOT:", response)

    print("\n" + "=" * 70)


# ==========================================
# 14. ASK YOUR OWN QUESTION
# ==========================================

# اكتبي سؤالك هنا وشغلي الخلية

# print(chat("العربية وقفت فجأة"))
