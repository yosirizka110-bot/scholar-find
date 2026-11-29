
import streamlit as st
import pickle
import re
import math
import numpy as np

from collections import Counter
from pathlib import Path


# ==================================================
# 1. KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="SCHOLAR FIND",
    page_icon="🎓",
    layout="wide"
)

# ==================================================
# 2. MEMUAT DATA BUNDLE
# ==================================================

DATA_PATH = Path(__file__).with_name("scholar_find_data.pkl")

with open(DATA_PATH, "rb") as file:
    data = pickle.load(file)

documents = data["documents"]
N = data["N"]

STOPWORDS = data["STOPWORDS"]
STEM_MAP = data["STEM_MAP"]

USE_LOWERCASE = data["USE_LOWERCASE"]
USE_STOPWORD = data["USE_STOPWORD"]
USE_STEMMING = data["USE_STEMMING"]

TF = data["TF"]
DF = data["DF"]
VOCABULARY = data["VOCABULARY"]
DOC_VECTORS = data["DOC_VECTORS"]

processed_docs = data["processed_docs"]
inverted_index = data["inverted_index"]

FACET_METADATA = data["FACET_METADATA"]
documents_with_facets = data["documents_with_facets"]

documents_by_id = {
    doc["id"]: doc for doc in documents
}

facets_by_id = {
    doc["id"]: doc for doc in documents_with_facets
}


# ==================================================
# 3. PREPROCESSING
# ==================================================

def tokenize(text):
    return re.findall(
        r"[A-Za-zÀ-ÿ0-9]+(?:-[A-Za-zÀ-ÿ0-9]+)?",
        str(text)
    )


def preprocess(text):
    tokens = tokenize(text)

    if USE_LOWERCASE:
        tokens = [t.lower() for t in tokens]

    if USE_STOPWORD:
        tokens = [
            t for t in tokens
            if t.lower() not in STOPWORDS
        ]

    if USE_STEMMING:
        tokens = [
            STEM_MAP.get(t.lower(), t.lower())
            for t in tokens
        ]

    return tokens


# ==================================================
# 4. BOOLEAN RETRIEVAL
# ==================================================

def boolean_search(query, operator="AND"):
    terms = preprocess(query)

    if not terms:
        return []

    operator = operator.upper()

    posting_sets = [
        set(inverted_index.get(term, []))
        for term in terms
    ]

    if operator == "AND":
        result = posting_sets[0].copy()

        for s in posting_sets[1:]:
            result &= s

    elif operator == "OR":
        result = set()

        for s in posting_sets:
            result |= s

    elif operator == "NOT":
        result = set(processed_docs.keys())

        for s in posting_sets:
            result -= s

    else:
        raise ValueError(
            "Operator harus AND, OR, atau NOT"
        )

    return sorted(result)


# ==================================================
# 5. TF-IDF RETRIEVAL
# ==================================================

def idf(term):
    df = DF.get(term, 0)

    if df == 0:
        return 0.0

    return math.log10(N / df)


def tfidf_search(query):
    q_terms = list(dict.fromkeys(preprocess(query)))
    rows = []

    for doc in documents:
        doc_id = doc["id"]
        score = 0.0
        detail = []

        for term in q_terms:
            tf = TF[doc_id].get(term, 0)
            df = DF.get(term, 0)
            term_idf = idf(term)
            contribution = tf * term_idf

            score += contribution

            detail.append({
                "term": term,
                "TF": tf,
                "DF": df,
                "IDF": term_idf,
                "TFxIDF": contribution
            })

        rows.append({
            "id": doc_id,
            "title": doc["title"],
            "score_tfidf": score,
            "detail": detail
        })

    return sorted(
        rows,
        key=lambda x: (-x["score_tfidf"], x["id"])
    )


# ==================================================
# 6. VSM + COSINE SIMILARITY
# ==================================================

def vector_from_tokens(tokens, vocabulary=VOCABULARY):
    counts = Counter(tokens)

    return np.array(
        [counts.get(term, 0) for term in vocabulary],
        dtype=float
    )


def cosine_similarity(vec_a, vec_b):
    dot = float(np.dot(vec_a, vec_b))
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


def vsm_search(query):
    q_tokens = preprocess(query)
    q_vector = vector_from_tokens(q_tokens)

    rows = []

    for doc in documents:
        doc_id = doc["id"]
        d_vector = DOC_VECTORS[doc_id]

        dot = float(np.dot(q_vector, d_vector))
        q_norm = float(np.linalg.norm(q_vector))
        d_norm = float(np.linalg.norm(d_vector))

        cosine = cosine_similarity(
            q_vector,
            d_vector
        )

        rows.append({
            "id": doc_id,
            "title": doc["title"],
            "dot_product": dot,
            "query_norm": q_norm,
            "doc_norm": d_norm,
            "cosine": cosine
        })

    return sorted(
        rows,
        key=lambda x: (-x["cosine"], x["id"])
    )


# ==================================================
# 7. FACETED SEARCH
# ==================================================

def apply_facets(
    results,
    jenjang,
    jenis_program,
    penyelenggara,
    cakupan_pendanaan
):
    filtered = []

    for result in results:
        doc_id = result["id"]
        metadata = facets_by_id[doc_id]

        if jenjang and jenjang not in metadata["jenjang"]:
            continue

        if (
            jenis_program
            and jenis_program != metadata["jenis_program"]
        ):
            continue

        if (
            penyelenggara
            and penyelenggara != metadata["penyelenggara"]
        ):
            continue

        if (
            cakupan_pendanaan
            and cakupan_pendanaan != metadata["cakupan_pendanaan"]
        ):
            continue

        filtered.append(result)

    return filtered


# ==================================================


# SCHOLAR FIND THEME
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #F1F5FF 0%, #F8F5FF 100%);
    color: #24345C;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

h1, h2, h3 {
    color: #334B87 !important;
}

div[data-testid="stForm"] {
    background: #FFFFFF;
    padding: 24px;
    border: 1px solid #E0E7FF;
    border-radius: 18px;
    box-shadow: 0 4px 18px rgba(75, 95, 150, 0.08);
}

.stTextInput input {
    border-radius: 10px;
    border-color: #CCD7F5;
}

div[data-baseweb="select"] > div {
    border-radius: 10px;
    border-color: #CCD7F5;
}

.stButton button,
.stFormSubmitButton button {
    background: #647FC4;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #4D67A8;
    color: white;
    border: none;
}

hr {
    border-color: #DCE4F8;
}
</style>
""", unsafe_allow_html=True)

# 8. ANTARMUKA SCHOLAR FIND
# ==================================================

st.title("🎓 SCHOLAR FIND")

st.subheader(
    "Intelligent Scholarship Information Retrieval System"
)

st.write(
    "Temukan informasi beasiswa dan program pendidikan "
    "yang sesuai dengan kebutuhanmu."
)

st.divider()

st.header("🔎 Pencarian Informasi")

# Pilihan metode pencarian

metode = st.selectbox(
    "Pilih metode pencarian",
    [
        "Boolean Retrieval",
        "TF-IDF",
        "VSM + Cosine Similarity"
    ]
)

operator = "AND"

if metode == "Boolean Retrieval":
    operator = st.selectbox(
        "Pilih operator Boolean",
        ["AND", "OR", "NOT"]
    )

# Form pencarian

with st.form("search_form"):
    query = st.text_input(
        "Masukkan kata kunci",
        placeholder="Contoh: beasiswa S1 mahasiswa aktif"
    )

    st.markdown("**Filter tambahan (Faceted Search)**")

    semua_jenjang = sorted({
        item
        for metadata in FACET_METADATA.values()
        for item in metadata["jenjang"]
    })

    semua_penyelenggara = sorted({
        metadata["penyelenggara"]
        for metadata in FACET_METADATA.values()
    })

    col1, col2 = st.columns(2)

    with col1:
        filter_jenjang = st.selectbox(
            "Jenjang pendidikan",
            ["Semua"] + semua_jenjang
        )

    with col2:
        filter_penyelenggara = st.selectbox(
            "Penyelenggara",
            ["Semua"] + semua_penyelenggara
        )

    submitted = st.form_submit_button(
        "🔍 Cari Beasiswa",
        use_container_width=True
    )


# ==================================================
# 9. MENJALANKAN PENCARIAN
# ==================================================

if submitted:

    if not query.strip():
        st.warning(
            "Masukkan kata kunci terlebih dahulu."
        )

    else:
        if metode == "Boolean Retrieval":
            ids = boolean_search(query, operator)

            results = [
                {"id": doc_id}
                for doc_id in ids
            ]

        elif metode == "TF-IDF":
            results = [
                item
                for item in tfidf_search(query)
                if item["score_tfidf"] > 0
            ]

        else:
            results = [
                item
                for item in vsm_search(query)
                if item["cosine"] > 0
            ]

        results = apply_facets(
            results,
            None if filter_jenjang == "Semua" else filter_jenjang,
            None,
            None if filter_penyelenggara == "Semua" else filter_penyelenggara,
            None
        )

        st.session_state["results"] = results
        st.session_state["last_query"] = query
        st.session_state["last_method"] = metode
        st.session_state["last_operator"] = operator


# ==================================================
# 10. MENAMPILKAN HASIL
# ==================================================

if "results" in st.session_state:

    results = st.session_state["results"]
    metode_terakhir = st.session_state["last_method"]

    st.divider()

    st.subheader("📚 Hasil Pencarian")

    st.caption(
        f"Kata kunci: {st.session_state['last_query']} "
        f"| Metode: {metode_terakhir}"
    )

    if metode_terakhir == "Boolean Retrieval":
        st.caption(
            f"Operator: {st.session_state['last_operator']}"
        )

    st.write(
        f"**Ditemukan {len(results)} dokumen.**"
    )

    if not results:
        st.info(
            "Tidak ditemukan dokumen yang sesuai. "
            "Coba gunakan kata kunci atau filter yang berbeda."
        )

    for nomor, result in enumerate(results, start=1):

        doc = documents_by_id[result["id"]]
        metadata = facets_by_id[result["id"]]

        with st.container(border=True):

            st.markdown(
                f"### {nomor}. {doc['title']}"
            )

            st.caption(
                f"ID Dokumen: {doc['id']}"
            )

            if metode_terakhir == "TF-IDF":
                st.write(
                    f"**Skor TF-IDF:** "
                    f"{result['score_tfidf']:.4f}"
                )

            elif metode_terakhir == "VSM + Cosine Similarity":
                st.write(
                    f"**Cosine Similarity:** "
                    f"{result['cosine']:.4f}"
                )

            st.write(doc["summary"])

            st.markdown("**Informasi program**")

            st.write(
                f"- Jenjang: {', '.join(metadata['jenjang'])}"
            )
            st.write(
                f"- Jenis program: {metadata['jenis_program']}"
            )
            st.write(
                f"- Penyelenggara: {metadata['penyelenggara']}"
            )
            st.write(
                f"- Cakupan pendanaan: {metadata['cakupan_pendanaan']}"
            )

            source = doc.get("source", "")

            if (
                isinstance(source, str)
                and source.startswith(("http://", "https://"))
            ):
                st.markdown(
                    f"[🔗 Kunjungi sumber informasi]({source})"
                )

st.divider()

st.caption(
    "SCHOLAR FIND | Mini Knowledge Intelligent System"
)
