import streamlit as st
from PIL import Image
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import MarianMTModel, MarianTokenizer
from gtts import gTTS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load BLIP-2 Pretrained
blip_processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
blip_model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-opt-2.7b",
    torch_dtype=torch.float16 if DEVICE=="cuda" else torch.float32
).to(DEVICE)

# Load Marian MT
mt_model_name = "Helsinki-NLP/opus-mt-en-id"
mt_tokenizer = MarianTokenizer.from_pretrained(mt_model_name)
mt_model = MarianMTModel.from_pretrained(mt_model_name).to(DEVICE)

st.title("🖼️ Image Captioning BLIP-2 + MarianMT + TTS")
uploaded = st.file_uploader("Upload Gambar", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Input Image", use_column_width=True)

    # BLIP-2 Caption EN
    with torch.no_grad():
        inputs = blip_processor(images=img, text="a photo of", return_tensors="pt").to(DEVICE)
        out = blip_model.generate(**inputs, max_new_tokens=40)
        caption_en = blip_processor.batch_decode(out, skip_special_tokens=True)[0]

    # Translate ID
    encoded = mt_tokenizer([caption_en], return_tensors="pt", padding=True).to(DEVICE)
    out = mt_model.generate(**encoded, max_new_tokens=80)
    caption_id = mt_tokenizer.batch_decode(out, skip_special_tokens=True)[0]

    st.subheader("Caption English")
    st.write(caption_en)

    st.subheader("Caption Indonesian")
    st.write(caption_id)

    # TTS
    tts = gTTS(caption_id, lang="id")
    audio_path = "tts_output.mp3"
    tts.save(audio_path)

    st.audio(audio_path, format="audio/mp3")
