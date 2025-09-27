fitimport streamlit as st
import PyPDF2
import io
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI()

def extract_pdf_text(pdf_path):
    """Extract text from page 1 of PDF file"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            # Extract text from page 1 only (index 0)
            if len(pdf_reader.pages) > 0:
                text = pdf_reader.pages[0].extract_text()
                return text
            else:
                return "PDF has no pages"
    except Exception as e:
        return f"Error reading PDF: {str(e)}"

def transcribe_audio_with_whisper(audio_bytes: bytes) -> tuple[str | None, str | None]:
    """Convert audio bytes to text using OpenAI Whisper"""
    try:
        audio_io = io.BytesIO(audio_bytes)
        audio_io.name = "input.wav"  # Whisper expects a file-like object with a name

        transcription = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_io,
        )
        return transcription.text, None
    except Exception as e:
        return None, f"Error transcribing audio: {str(e)}"

# Main app
st.set_page_config(page_title="Ordering App", layout="wide")

# Sidebar with Menu
with st.sidebar:
    st.header("Menu")
    
    # Extract and display PDF text
    pdf_text = extract_pdf_text("Menu.pdf")
    st.text(pdf_text)

# Main content area
st.title("Place your Order")

# Initialize session state for audio processing
if 'audio_processed' not in st.session_state:
    st.session_state.audio_processed = False
if 'transcribed_text' not in st.session_state:
    st.session_state.transcribed_text = ""

# Voice recording section
st.subheader("Voice Order")

# Audio input widget
audio_data = st.audio_input(
    label="Click the microphone to record your order",
    help="Click to start recording, click again to stop"
)

# Process audio when new recording is available
if audio_data is not None and not st.session_state.audio_processed:
    wav_bytes = audio_data.getvalue()
    
    # Debug: Show audio info
    st.write(f"Audio data size: {len(wav_bytes)} bytes")
    st.write(f"Audio data type: {type(wav_bytes)}")
    
    if wav_bytes:
        with st.spinner("Processing your audio..."):
            text, error = transcribe_audio_with_whisper(wav_bytes)
        
        if text:
            st.success("✅ Audio transcribed successfully!")
            st.session_state.transcribed_text = text
            st.session_state.audio_processed = True
            st.rerun()
        else:
            st.error(f"❌ Transcription failed: {error}")

# Reset flag when audio is cleared
elif audio_data is None and st.session_state.audio_processed:
    st.session_state.audio_processed = False

# Display transcribed text
if st.session_state.transcribed_text:
    st.subheader("Your Order")
    st.text_area("", value=st.session_state.transcribed_text, height=100, disabled=True)
