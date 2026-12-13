import numpy as np
import torch
import streamlit as st
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Change this to your own model on the Hugging Face Hub (USERNAME/model-name)
MODEL_ID = "MalakSeliim/distilbert-squad2-qa"
THRESHOLD = -1.5      # best no-answer threshold found on the SQuAD 2.0 validation set
WARN_BELOW = 0.95     # warn the user when the confidence is lower than this
MAX_LEN, STRIDE = 384, 128

st.set_page_config(page_title="Question Answering System")


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    mdl = AutoModelForQuestionAnswering.from_pretrained(MODEL_ID).eval()
    return tok, mdl


tokenizer, model = load_model()


@torch.no_grad()
def answer_question(question, context, n_best=20, max_answer_len=30):
    enc = tokenizer(question.strip(), context, max_length=MAX_LEN, truncation="only_second",
                    stride=STRIDE, return_overflowing_tokens=True, return_offsets_mapping=True,
                    padding="max_length", return_tensors="pt")
    offsets = enc.pop("offset_mapping")
    enc.pop("overflow_to_sample_mapping")
    enc.pop("token_type_ids", None)
    out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
    s_all, e_all = out.start_logits.numpy(), out.end_logits.numpy()
    best_text, best_score, null_score = "", -1e9, 1e9
    for fi in range(s_all.shape[0]):
        seq_ids = enc.sequence_ids(fi)
        s, e = s_all[fi], e_all[fi]
        null_score = min(null_score, s[0] + e[0])
        for si in np.argsort(s)[-1:-n_best - 1:-1]:
            for ei in np.argsort(e)[-1:-n_best - 1:-1]:
                if seq_ids[si] != 1 or seq_ids[ei] != 1:
                    continue
                if ei < si or ei - si + 1 > max_answer_len:
                    continue
                if s[si] + e[ei] > best_score:
                    best_score = s[si] + e[ei]
                    best_text = context[offsets[fi][si][0]:offsets[fi][ei][1]]
    margin = best_score - null_score
    return {"answer": best_text, "has_answer": (null_score - best_score) <= THRESHOLD,
            "confidence": float(1 / (1 + np.exp(-margin)))}


def read_upload(f):
    if f is None:
        return ""
    if f.name.lower().endswith(".pdf"):
        return " ".join((page.extract_text() or "") for page in PdfReader(f).pages)
    return f.read().decode("utf-8", errors="ignore")


def make_chunks(text, size=200, overlap=50):
    words = text.split()
    if len(words) <= size + overlap:
        return [" ".join(words)]
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]


st.title("Question Answering System")
st.write("Paste a paragraph **or** upload a PDF / text file, then ask a question about it. "
         "The model (DistilBERT fine-tuned on SQuAD 2.0) finds the answer inside your text, "
         "or says that the text does not contain it.")

pasted = st.text_area("Paragraph (optional if you upload a file)", height=200)
upload = st.file_uploader("Upload a PDF or .txt file (optional)", type=["pdf", "txt"])
question = st.text_input("Your question")

if st.button("Get answer", type="primary"):
    text = (pasted or "").strip()
    if upload is not None:
        text = (text + "\n" + read_upload(upload)).strip()
    if not question.strip():
        st.warning("Please type a question.")
    elif not text:
        st.warning("Please paste a paragraph or upload a file.")
    else:
        chunks = make_chunks(text)
        if len(chunks) > 1:   # long document: only look at the most relevant chunks
            tfidf = TfidfVectorizer(stop_words="english").fit(chunks + [question])
            sims = cosine_similarity(tfidf.transform([question]), tfidf.transform(chunks))[0]
            chunks = [chunks[i] for i in sims.argsort()[::-1][:3]]
        best = None
        with st.spinner("Reading..."):
            for ch in chunks:
                r = answer_question(question, ch)
                if r["has_answer"] and (best is None or r["confidence"] > best[0]["confidence"]):
                    best = (r, ch)
        if best is None:
            st.info("No answer found in the text.")
        else:
            r, ch = best
            st.success(r["answer"])
            st.write(f"Confidence: **{r['confidence']:.0%}**")
            if r["confidence"] < WARN_BELOW:
                st.warning("Low confidence, please double-check this answer.")
            with st.expander("Part of the text the answer came from"):
                st.write(ch)
