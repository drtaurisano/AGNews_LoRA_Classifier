import streamlit as st

st.set_page_config(
    page_title="AG News Classifier",
    page_icon="📰",
    layout="centered"
)

st.title("📰 AG News Classification")
st.write(
    "Classify a news article using a Qwen model "
    "fine-tuned with LoRA."
)

article = st.text_area(
    "Enter a news article:",
    height=200,
    placeholder="Paste your news article here..."
)

if st.button("Classify Article"):
    if article.strip():
        st.info("Model loading and classification will be added next.")
    else:
        st.warning("Please enter a news article.")
