
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ---------------------------------
# Application configuration
# ---------------------------------

st.set_page_config(
    page_title="AG News Classifier",
    page_icon="📰",
    layout="centered"
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM_INSTRUCTION = (
    "You are a news classification assistant. "
    "Classify news articles into exactly one of these categories: "
    "World, Sports, Business, or Sci/Tech. "
    "Respond with only the category name."
)

# ---------------------------------
# Load the saved LoRA model
# ---------------------------------

@st.cache_resource
def load_model():

    token = st.secrets["HF_TOKEN"]
    repo_id = st.secrets["HF_REPO_ID"]

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        token=token
    )

    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        token=token,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        repo_id,
        token=token,
        is_trainable=False
    )

    model.eval()

    return tokenizer, model


# ---------------------------------
# User interface
# ---------------------------------

st.title("📰 AG News Classification")

st.write(
    "Classify a news article using Qwen2.5-0.5B "
    "fine-tuned with LoRA."
)

st.caption(
    "Categories: World | Sports | Business | Sci/Tech"
)

article = st.text_area(
    "Enter a news article:",
    height=220,
    placeholder="Paste your news article here..."
)

if st.button("Classify Article", type="primary"):

    if not article.strip():
        st.warning("Please enter a news article.")

    else:
        try:
            with st.spinner("Loading model and classifying article..."):

                tokenizer, model = load_model()

                messages = [
                    {
                        "role": "system",
                        "content": SYSTEM_INSTRUCTION
                    },
                    {
                        "role": "user",
                        "content": article.strip()
                    }
                ]

                prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True
                )

                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=256
                )

                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=8,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id
                    )

                input_length = inputs["input_ids"].shape[1]

                prediction = tokenizer.decode(
                    outputs[0][input_length:],
                    skip_special_tokens=True
                ).strip()

                prediction = prediction.split()[0].strip(".,:")

                valid_categories = [
                    "World",
                    "Sports",
                    "Business",
                    "Sci/Tech"
                ]

                normalized = prediction.lower()

                if normalized == "science/tech":
                    prediction = "Sci/Tech"

                elif normalized in ["world", "sports", "business"]:
                    prediction = normalized.title()

                elif normalized == "sci/tech":
                    prediction = "Sci/Tech"

                if prediction not in valid_categories:
                    st.warning(
                        f"The model returned an unexpected result: {prediction}"
                    )
                else:
                    st.success("Classification complete!")
                    st.subheader(f"Predicted Category: {prediction}")

        except Exception as e:
            st.error("The model could not complete the classification.")
            st.exception(e)
