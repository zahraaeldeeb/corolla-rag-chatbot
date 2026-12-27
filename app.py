import csv
import os
import re
from urllib.parse import quote

import streamlit as st
from pydantic import BaseModel, Field
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


st.set_page_config(page_title="دكتور كورولا", page_icon="🚗", layout="centered")


# ---------- الشكل ----------
def car(color):
    svg = f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 80'>
<path d='M8 58V45q2-8 22-11L62 14q6-4 14-4h42q10 0 18 8l22 18q34 3 36 14v8z' fill='{color}'/>
<path d='M68 19L46 35h48V17H76zM102 17v18h46l-20-16q-3-2-8-2z' fill='#bfe9ff'/>
<rect x='184' y='43' width='11' height='7' rx='3' fill='#fff3a0'/>
<g fill='#111' stroke='#cfd3dc' stroke-width='5'><circle cx='50' cy='60' r='14'/><circle cx='152' cy='60' r='14'/></g></svg>"""
    return 'url("data:image/svg+xml,' + quote(svg) + '")'


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700&family=Lalezar&display=swap');
.stApp{background:linear-gradient(#0d1140 0%,#3b1f63 55%,#ff8a4c 82%,#1d1d27 82%);direction:rtl;font-family:Cairo,sans-serif}
header[data-testid="stHeader"],[data-testid="stBottom"],[data-testid="stBottom"]>div{background:transparent}
.block-container{position:relative;z-index:2;padding-bottom:12rem}
h1{font-family:Lalezar,cursive!important;color:#ffd23f;text-align:center;font-size:3rem!important;text-shadow:0 4px 0 #c2355a}
[data-testid="stChatMessage"]{background:rgba(255,255,255,.95);border-radius:18px;text-align:right;animation:pop .35s ease-out}
[data-testid="stChatMessage"] *{color:#171a35}
.stButton button{width:100%;border:2px solid #ffd23f;background:#171a35;color:#fff;border-radius:30px;transition:.2s}
.stButton button:hover{transform:translateY(-4px) rotate(-1deg);background:#ffd23f;color:#171a35}
.road{position:fixed;left:0;right:0;bottom:0;height:18vh;pointer-events:none;z-index:1}
.road:after{content:"";position:absolute;top:48%;left:0;right:0;height:5px;background:repeating-linear-gradient(90deg,#ffd23f 0 40px,transparent 40px 80px);animation:lane .8s linear infinite}
.car{position:absolute;width:150px;height:60px;background-size:contain;background-repeat:no-repeat;left:-170px;animation:drive linear infinite}
.a{top:-20px;background-image:RED;animation-duration:7s}
.b{top:45%;background-image:BLUE;animation-duration:11s;animation-delay:-4s}
.c{top:5%;width:110px;background-image:GREEN;animation-duration:15s;animation-delay:-9s}
@keyframes drive{to{left:105%}}
@keyframes lane{to{background-position:80px 0}}
@keyframes pop{from{opacity:0;transform:scale(.9)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}.car{left:20%}}
[data-testid="stForm"]{background:rgba(13,17,64,.85);border:3px solid #ffd23f;border-radius:24px;padding:14px;box-shadow:0 0 28px #ffd23f88}
[data-testid="stTextInput"] input{background:#fff!important;color:#171a35!important;-webkit-text-fill-color:#171a35;font-size:1.15rem;text-align:right;direction:rtl}
[data-testid="stFormSubmitButton"] button{width:100%;background:#ff4d6d;color:#fff;border:0;border-radius:30px;font-weight:700;transition:.2s}
[data-testid="stFormSubmitButton"] button:hover{transform:scale(1.03);background:#ff7a3d;color:#fff}
.sky{position:fixed;inset:0 0 40% 0;pointer-events:none;z-index:0;background-image:radial-gradient(2px 2px at 20px 30px,#fff,transparent),radial-gradient(1.5px 1.5px at 90px 80px,#fff,transparent),radial-gradient(1px 1px at 150px 40px,#fff,transparent);background-size:180px 130px;animation:twinkle 2.5s ease-in-out infinite alternate}
.moon{position:fixed;top:70px;left:7%;width:60px;height:60px;border-radius:50%;box-shadow:-14px 10px 0 #fff1b0;pointer-events:none}
@keyframes twinkle{to{opacity:.35}}
.hero{text-align:center;margin-bottom:18px}
.hero .name{font-family:Lalezar,cursive;font-size:3.6rem;color:#ffd23f;text-shadow:0 4px 0 #c2355a;line-height:1.3}
.hero .ask{font-size:1.5rem;font-weight:700;color:#fff;animation:pop .8s ease-out}
</style>
<div class="sky"></div><div class="moon"></div>
<div class="road"><div class="car c"></div><div class="car a"></div><div class="car b"></div></div>
"""
CSS = CSS.replace("RED", car("#ff4d6d")).replace("BLUE", car("#2ec4ff")).replace("GREEN", car("#4ade80"))
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """<div class="hero"><div class="name">دكتور كورولا</div>
    <div class="ask">أخبار عربيتك إيه النهارده؟</div></div>""",
    unsafe_allow_html=True,
)


# ---------- البوت ----------
class Choice(BaseModel):
    choice: int = Field(description="رقم العطل من 1 لـ 4، أو 0 لو مفيش")


CAR_WORDS = [
    "عربية", "عربيه", "فرامل", "موتور", "فتيس", "دركسيون", "كاوتش", "بطارية",
    "تكييف", "ردياتير", "مارش", "بنزين", "عفشة", "دبرياج", "شكمان", "خبط",
    "مطب", "طقطقة", "تكتكة", "صفير", "صفارة", "ونة", "رعشة", "بترعش",
    "تفتفة", "بتسخن", "سخونة", "حرارة", "لمبة", "دخان", "تهريب", "زيت",
    "بتدور", "بتطفي", "بتسحب", "بتحدف",
]
USAGE = ["ازاي اغير", "ازاي استخدم", "ازاي اشغل", "ازاي افتح", "ازاي اقفل", "ازاي اظبط", "زرار"]

TIRE = """تغيير الكاوتش:
1. اركن على أرض مستوية، شد فرامل اليد، وحط الفتيس على P لو أوتوماتيك.
2. اطفي الموتور وشغّل الانتظار، وثبّت العربية كويس.
3. فك الصواميل سنة والعربية على الأرض.
4. ارفع من نقطة الكوريك المحددة في كتالوج عربيتك، ومتدخلش تحت العربية.
5. غيّر العجلة واربط الصواميل مبدئيًا.
6. نزّل العربية واربط الصواميل بعزم الربط المحدد في كتالوج نفس موديلك.
📖 راجع الكتالوج قبل ما تبدأ."""


def get_api_key():
    # يدعم Streamlit Secrets أو متغيرات البيئة، ويعرض رسالة واضحة لو المفتاح ناقص.
    try:
        key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


@st.cache_resource(show_spinner="بنجهّز قاعدة بيانات الأعطال... أول مرة ممكن تاخد شوية وقت")
def load_resources(api_key):
    required_files = ["corolla_rag.md", "obd2-codes.csv"]
    missing = [name for name in required_files if not os.path.exists(name)]
    if missing:
        raise FileNotFoundError("ملفات ناقصة في GitHub: " + ", ".join(missing))

    with open("corolla_rag.md", encoding="utf-8") as f:
        guide_text = f.read()

    guide = [
        Document(page_content=body)
        for _, body in re.findall(
            r"### CHUNK_START id=(COR-\d+)\n(.*?)\n### CHUNK_END id=\1",
            guide_text,
            re.S,
        )
    ]
    if not guide:
        raise ValueError("ملف corolla_rag.md موجود، لكن مفيهوش Chunks بالتنسيق المتوقع.")

    with open("obd2-codes.csv", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "code" not in reader.fieldnames:
            raise ValueError("ملف obd2-codes.csv لازم يحتوي على عمود اسمه code.")
        codes = {
            row["code"].strip().upper(): "\n".join(f"{k}: {v}" for k, v in row.items())
            for row in reader
            if row.get("code")
        }

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    guide_db = FAISS.from_documents(guide, embeddings)

    pdf_db = None
    if os.path.exists("OM12F00U.pdf"):
        pages = []
        for page_number, page in enumerate(PdfReader("OM12F00U.pdf").pages, 1):
            page_text = page.extract_text() or ""
            if len(page_text.strip()) > 100:
                pages.append(Document(
                    page_content=page_text,
                    metadata={"page": page_number},
                ))

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        pdf_chunks = splitter.split_documents(pages)
        if pdf_chunks:
            pdf_db = FAISS.from_documents(pdf_chunks, embeddings)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0,
        max_retries=2,
    )
    return guide, codes, guide_db, pdf_db, llm


def make_chain(llm, system_prompt, output_parser=None):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}"),
    ])
    return prompt | llm | (output_parser or StrOutputParser())


def answer_question(question, resources):
    guide, codes, guide_db, pdf_db, llm = resources

    if "كاوتش" in question and any(word in question for word in ["اغير", "أغير", "تغيير"]):
        return TIRE

    found_codes = [
        code for code in re.findall(r"[PBCU][0-9A-F]{4}", question.upper())
        if code in codes
    ]
    if found_codes:
        return "\n\n".join(codes[code] for code in found_codes)

    if pdf_db and any(word in question for word in USAGE):
        translate_chain = make_chain(
            llm,
            "Translate this Egyptian Arabic car question to English. Translation only.",
        )
        english_question = translate_chain.invoke({"question": question})
        docs = pdf_db.similarity_search(english_question, k=4)
        context = "\n\n".join(doc.page_content for doc in docs)

        manual_chain = ChatPromptTemplate.from_messages([
            ("system", "رد بالمصري من كلام الكتالوج ده بس، ولو مش فيه قول معرفش.\n\n{context}"),
            ("human", "{question}"),
        ]) | llm | StrOutputParser()

        answer = manual_chain.invoke({"context": context, "question": question})
        pages = sorted({doc.metadata["page"] for doc in docs if "page" in doc.metadata})
        return f"{answer}\n\n📖 راجع صفحات الـ PDF: {pages}"

    if not any(word in question for word in CAR_WORDS):
        gate_chain = make_chain(
            llm,
            "رد بكلمة واحدة: CAR لو السؤال عن العربيات، أو OTHER لو غير كده.",
        )
        label = gate_chain.invoke({"question": question})
        if not label.strip().upper().startswith("CAR"):
            return "أنا بفهم في أعطال الكورولا بس يا ريس."

    docs = guide_db.similarity_search(question, k=4)
    if not docs:
        return "ملقتش معلومة مناسبة في الدليل. اعرض العربية على فني متخصص."

    parser = JsonOutputParser(pydantic_object=Choice)
    selection_prompt = ChatPromptTemplate.from_messages([
        ("system", "اختار العطل الأنسب من الاختيارات فقط. 'العربية' يعني السيارة.\n{format}\n\n{options}"),
        ("human", "{question}"),
    ])
    selection_chain = selection_prompt | llm | parser

    options = "\n\n".join(
        f"{index}) {doc.page_content}"
        for index, doc in enumerate(docs, 1)
    )
    try:
        result = selection_chain.invoke({
            "format": parser.get_format_instructions(),
            "options": options,
            "question": question,
        })
        choice = int(result.get("choice", 0))
    except Exception:
        choice = 0

    if 1 <= choice <= len(docs):
        answer = "\n".join(docs[choice - 1].page_content.split("\n")[1:])
    else:
        answer = "معنديش معلومة مؤكدة عن العطل ده في الداتا الحالية، اعرض العربية على ميكانيكي."

    if any(word in question for word in ["سخن", "سخون", "حرارة"]):
        hot_chunks = [
            doc.page_content for doc in guide
            if "ارتفاع الحرارة (سخونة)" in doc.page_content
        ]
        if hot_chunks and "التصرف والحل: " in hot_chunks[0]:
            warning = hot_chunks[0].split("التصرف والحل: ", 1)[1].splitlines()[0]
            answer = f"⚠️ الأول: {warning}\n\n{answer}"

    return answer


# ---------- الشات ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.form("ask", clear_on_submit=True):
    typed = st.text_input(
        "سؤالك",
        placeholder="اكتب العطل أو الكود هنا...",
        label_visibility="collapsed",
    )
    sent = st.form_submit_button("اسأل الميكانيكي 🚀")

picked = None
for col, sample in zip(
    st.columns(3),
    ["الفرامل بتصفر", "كود P0300", "ازاي اغير الكاوتش"],
):
    if col.button(sample):
        picked = sample

question = (typed.strip() if sent else "") or picked

if question:
    # الإجابات الثابتة وأكواد OBD لا تحتاج اتصال Gemini أو تحميل Embeddings.
    is_tire_question = "كاوتش" in question and any(
        word in question for word in ["اغير", "أغير", "تغيير"]
    )
    found_codes = [
        code for code in re.findall(r"[PBCU][0-9A-F]{4}", question.upper())
    ]

    if is_tire_question:
        answer = TIRE
    else:
        api_key = get_api_key()
        if not api_key:
            st.error(
                "مفتاح Gemini API مش متضاف. افتحي App settings ثم Secrets "
                "وضيفي GEMINI_API_KEY = \"مفتاحك\"."
            )
            answer = None
        else:
            try:
                with st.spinner("بنكشف على العربية... أول تشغيل ممكن ياخد وقت لتحميل الـ Embeddings"):
                    resources = load_resources(api_key)
                    answer = answer_question(question, resources)
            except Exception as exc:
                st.error(f"حصل خطأ أثناء تشغيل المساعد: {type(exc).__name__}: {exc}")
                answer = None

    if answer:
        st.session_state.messages.insert(0, (question, answer))

for user_question, assistant_answer in st.session_state.messages:
    with st.chat_message("user", avatar="🚗"):
        st.markdown(user_question)
    with st.chat_message("assistant", avatar="🧑‍🔧"):
        st.markdown(assistant_answer.replace("\n", "  \n"))
