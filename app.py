import streamlit as st
import tempfile
import os
import time
from pydub import AudioSegment
from faster_whisper import WhisperModel
import ffmpeg
from docx import Document
from together import Together
from dotenv import load_dotenv

load_dotenv()
api = os.getenv('TOGETHER_API_KEY')
client = Together()
client.api_key = api

# Load Whisper Model
model = WhisperModel("base", compute_type="int8")  # use float16/float32 for GPU

# Normalize audio
def normalize_audio(audio):
    return audio.apply_gain(-audio.max_dBFS)

# Convert video to audio
def convert_video_to_audio(file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as video_file:
            video_file_path = video_file.name
            video_file.write(file.getbuffer())
        audio_file_path = video_file_path.replace(".mp4", ".wav")

        ffmpeg.input(video_file_path).output(
            audio_file_path,
            format="wav",
            ac=1,
            ar="16k",
            loglevel="error"
        ).run(overwrite_output=True)

        os.remove(video_file_path)
        return audio_file_path
    except Exception as e:
        raise ValueError(f"Error during video to audio conversion: {str(e)}")

# Transcribe video
def transcribe_video(file):
    try:
        total_start = time.time()
        conversion_start = time.time()
        audio_path = convert_video_to_audio(file)
        conversion_time = time.time() - conversion_start
        print("1", conversion_time)

        audio_start = time.time()
        audio = AudioSegment.from_wav(audio_path)
        audio = normalize_audio(audio)
        audio_processing_time = time.time() - audio_start
        print("2", audio_processing_time)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio_file:
            temp_audio_path = temp_audio_file.name
            audio.export(temp_audio_path, format="wav")

        segments, _ = model.transcribe(temp_audio_path)
        transcription_text = " ".join([segment.text for segment in segments])

        os.remove(temp_audio_path)
        os.remove(audio_path)

        total_time = time.time() - total_start
        print("3", total_time)
        return transcription_text
    except Exception as e:
        return f"Error in video transcription: {str(e)}"

# Chunk text
def chunk_text(content, max_tokens=4000):
    lines = content.splitlines()
    chunk = []
    current_length = 0
    for line in lines:
        token_count = len(line.split())
        if current_length + token_count > max_tokens:
            yield "\n".join(chunk)
            chunk = []
            current_length = 0
        chunk.append(line)
        current_length += token_count
    if chunk:
        yield "\n".join(chunk)

# Summarize text
def summarize_text(transcription, user_prompt=None):
    try:
        if not user_prompt:
            user_prompt = (
                "You are a great text summarizer.\n"
                "- Summarize the provided training transcription.\n"
                "- Preserve meaning, context, and highlight the key points.\n"
            )
        full_prompt = f"{user_prompt}\n{transcription}"
        messages = [
            {"role": "system", "content": "You are an expert text summarizer."},
            {"role": "user", "content": full_prompt}
        ]

        response = client.chat.completions.create(
            model="meta-llama/Llama-3.3-70B-Instruct-Turbo-Free",
            messages=messages,
            temperature=0.1
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating summary: {str(e)}"

# Save summary to Word
# def save_summary_to_word(summary_text, filename):
#     document = Document()
#     document.add_heading("Session Summary", 0)
#     document.add_paragraph(summary_text)
#     file_path = f"/tmp/{filename}.docx"
#     document.save(file_path)
#     return file_path

def save_summary_to_word(summary_text, filename):
    document = Document()
    document.add_heading("Session Summary", 0)
    document.add_paragraph(summary_text)

    # Use a proper temporary directory for any OS
    temp_dir = tempfile.gettempdir()
    file_path = os.path.join(temp_dir, f"{filename}.docx")

    document.save(file_path)
    return file_path

# Streamlit UI
st.title("KT Summarizer")

video_file = st.file_uploader("Upload Video", type=["mp4", "mov"])

if video_file is not None:
    custom_prompt = st.text_area(" ", placeholder="Optional: Enter Custom Prompt.")

if st.button("Transcribe and Summarize"):
    if not video_file:
        st.error("Please upload a video file.")
    else:
        with st.spinner("Processing and transcribing..."):
            transcription_text = transcribe_video(video_file)
        st.subheader("Transcription Output:")
        st.text_area("Transcription", transcription_text, height=400)
        if transcription_text is not None:
            summary_chunks = []
            with st.spinner("Generating summary..."):
                for chunk in chunk_text(transcription_text):
                    summary_text = summarize_text(chunk, custom_prompt)
                    summary_chunks.append(summary_text)
            final_summary = "\n\n".join(summary_chunks)
            st.subheader("Summary Output:")
            st.text_area("Summary", final_summary, height=400)
            video_filename = video_file.name.rsplit(".", 1)[0]
            summary_filename = f"{video_filename}_summary"
            docx_path = save_summary_to_word(final_summary, summary_filename)
            with open(docx_path, "rb") as docx_file:
                st.download_button(
                    label="Download Summary as Word",
                    data=docx_file,
                    file_name=f"{summary_filename}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                )
