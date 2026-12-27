import csv, re, os
from urllib.parse import quote
import streamlit as st
import torch
from pydantic import BaseModel, Field
from pypdf import PdfReader
from transformers import BitsAndBytesConfig
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFacePipeline

st.set_page_config(page_title="دكتور كورولا", page_icon="🚗")

# ---------- الشكل ----------
def car(color):
    svg = f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 200 80'>
<path d='M8 58V45q2-8 22-11L62 14q6-4 14-4h42q10 0 18 8l22 18q34 3 36 14v8z' fill='{color}'/>
<path d='M68 19L46 35h48V17H76zM102 17v18h46l-20-16q-3-2-8-2z' fill='#bfe9ff'/>
<rect x='184' y='43' width='11' height='7' rx='3' fill='#fff3a0'/>
<g fill='#111' stroke='#cfd3dc' stroke-width='5'><circle cx='50' cy='60' r='14'/><circle cx='152' cy='60' r='14'/></g></svg>"""
    return "url(\"data:image/svg+xml," + quote(svg) + "\")"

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
st.markdown("""<div class="hero"><div class="name">دكتور كورولا</div>
<div class="ask">أخبار عربيتك إيه النهارده؟</div></div>""", unsafe_allow_html=True)

# ---------- البوت ----------
class Choice(BaseModel):
    choice: int = Field(description="رقم العطل من 1 لـ 4، أو 0 لو مفيش")

CAR_WORDS = ["عربية", "عربيه", "فرامل", "موتور", "فتيس", "دركسيون", "كاوتش", "بطارية", "تكييف",
             "ردياتير", "مارش", "بنزين", "عفشة", "دبرياج", "شكمان", "خبط", "مطب", "طقطقة", "تكتكة",
             "صفير", "صفارة", "ونة", "رعشة", "بترعش", "تفتفة", "بتسخن", "سخونة", "حرارة", "لمبة",
             "دخان", "تهريب", "زيت", "بتدور", "بتطفي", "بتسحب", "بتحدف"]
USAGE = ["ازاي اغير", "ازاي استخدم", "ازاي اشغل", "ازاي افتح", "ازاي اقفل", "ازاي اظبط", "زرار"]
TIRE = """تغيير الكاوتش:
1. اركن على أرض مستوية، شد فرامل اليد، حط على P، اطفي الموتور وشغّل الانتظار.
2. حط سنادة عند العجلة المقابلة.
3. فك الصواميل سنة والعربية على الأرض.
4. ارفع من نقطة الكوريك اللي في الكتالوج، ومتدخلش تحت العربية.
5. غيّر العجلة واربط الصواميل بالإيد.
6. نزّل العربية واربط بشكل متقاطع (103 نيوتن متر).
📖 راجع الكتالوج قبل ما تبدأ."""

@st.cache_resource(show_spinner="بنسخّن الموتور... أول مرة بتاخد كام دقيقة")
def load():
    with open("corolla_rag.md", encoding="utf-8") as f:
        guide = [Document(page_content=b) for _, b in re.findall(
            r"### CHUNK_START id=(COR-\d+)\n(.*?)\n### CHUNK_END id=\1", f.read(), re.S)]
    with open("obd2-codes.csv", encoding="utf-8-sig") as f:
        codes = {r["code"].strip().upper(): "\n".join(f"{k}: {v}" for k, v in r.items())
                 for r in csv.DictReader(f)}
    emb = HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
    guide_db = FAISS.from_documents(guide, emb)
    pdf_db = None
    if os.path.exists("OM12F00U.pdf"):
        pages = [Document(page_content=p.extract_text(), metadata={"page": i})
                 for i, p in enumerate(PdfReader("OM12F00U.pdf").pages, 1)]
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        pdf_db = FAISS.from_documents(splitter.split_documents(
            [d for d in pages if len(d.page_content.strip()) > 100]), emb)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    llm = ChatHuggingFace(llm=HuggingFacePipeline.from_model_id(
        model_id="Qwen/Qwen2.5-7B-Instruct", task="text-generation",
        model_kwargs={"quantization_config": quant, "device_map": "auto"},
        pipeline_kwargs={"max_new_tokens": 500, "do_sample": False,
                         "repetition_penalty": 1.1, "return_full_text": False}))
    return guide, codes, guide_db, pdf_db, llm

def chain(system, parser=None):
    return ChatPromptTemplate.from_messages(
        [("system", system), ("human", "{question}")]) | llm | (parser or StrOutputParser())

def bot(q):
    global guide, codes, guide_db, pdf_db, llm
    guide, codes, guide_db, pdf_db, llm = load()
    if "كاوتش" in q and any(w in q for w in ["اغير", "أغير", "تغيير"]):
        return TIRE
    found = [c for c in re.findall(r"[PBCU][0-9A-F]{4}", q.upper()) if c in codes]
    if found:
        return "\n\n".join(codes[c] for c in found)
    if pdf_db and any(w in q for w in USAGE):
        english = chain("Translate this Egyptian Arabic car question to English. Translation only.").invoke({"question": q})
        docs = pdf_db.similarity_search(english, k=4)
        answer = chain("رد بالمصري من كلام الكتالوج ده بس، ولو مش فيه قول معرفش.\n\n{context}").invoke(
            {"context": "\n\n".join(d.page_content for d in docs), "question": q})
        return f"{answer}\n\n📖 راجع صفحات الـ PDF: {sorted({d.metadata['page'] for d in docs})}"
    if not any(w in q for w in CAR_WORDS):
        label = chain("رد بكلمة واحدة: CAR لو السؤال عن العربيات، أو OTHER لو غير كده.").invoke({"question": q})
        if not label.strip().upper().startswith("CAR"):
            return "أنا بفهم في أعطال الكورولا بس يا ريس."
    docs = guide_db.similarity_search(q, k=4)
    parser = JsonOutputParser(pydantic_object=Choice)
    try:
        n = int(chain("اختار العطل المناسب. 'العربية' يعني السيارة.\n{format}\n\n{options}", parser).invoke({
            "format": parser.get_format_instructions(), "question": q,
            "options": "\n\n".join(f"{i}) {d.page_content}" for i, d in enumerate(docs, 1))})["choice"])
    except Exception:
        n = 0
    answer = ("\n".join(docs[n - 1].page_content.split("\n")[1:]) if 1 <= n <= len(docs)
              else "معنديش معلومة عن العطل ده، اعرض العربية على ميكانيكي.")
    if any(w in q for w in ["سخن", "سخون", "حرارة"]):
        hot = next(d.page_content for d in guide if "ارتفاع الحرارة (سخونة)" in d.page_content)
        answer = f"⚠️ الأول: {hot.split('التصرف والحل: ')[1].splitlines()[0]}\n\n{answer}"
    return answer

# ---------- الشات ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.form("ask", clear_on_submit=True):
    typed = st.text_input("سؤالك", placeholder="اكتب العطل أو الكود هنا...", label_visibility="collapsed")
    sent = st.form_submit_button("اسأل الميكانيكي 🚀")

picked = None
for col, sample in zip(st.columns(3), ["الفرامل بتصفر", "كود P0300", "ازاي اغير الكاوتش"]):
    if col.button(sample):
        picked = sample

def show(role, text):
    with st.chat_message(role, avatar="🧑‍🔧" if role == "assistant" else "🚗"):
        st.markdown(text.replace("\n", "  \n"))

question = (typed.strip() if sent else "") or picked
if question:
    with st.spinner("بنكشف على العربية..."):
        answer = bot(question)
    st.session_state.messages.insert(0, (question, answer))

# الأحدث فوق، تحت خانة الكتابة على طول
for q, a in st.session_state.messages:
    show("user", q)
    show("assistant", a)
