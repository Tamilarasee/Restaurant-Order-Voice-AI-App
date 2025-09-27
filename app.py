import streamlit as st
import PyPDF2
import io
import hashlib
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


def build_initial_messages(menu_text: str, transcription: str) -> list[dict]:
    """Build the initial system + user messages to prime the chat model.

    - system: tells the assistant about the menu and role (restaurant assistant)
    - user: provides the customer's transcribed utterance and asks for order confirmation
    """
    system_msg = {
        "role": "system",
        "content": (
            "You are a helpful restaurant order assistant. Use the provided menu to help the user place a correct order. "
            "Ask clarifying questions if the user request is ambiguous, confirm items, sizes, quantities, and repeat a final order summary. "
            "Do not assume items not on the menu. If the user asks for an item not on the menu, suggest closest alternatives from the menu."
        ),
    }

    # Include the menu as context
    menu_msg = {
        "role": "system",
        "content": f"Menu:\n{menu_text}",
    }

    # The user's initial message is the transcription
    user_msg = {
        "role": "user",
        "content": (
            f"Customer said: {transcription}\n\nPlease help finalize the order according to the menu. "
            "Ask clarifying questions, confirm quantities, and provide a final order list when ready."
        ),
    }

    return [system_msg, menu_msg, user_msg]


def send_chat_message(messages: list[dict]) -> tuple[str | None, str | None]:
    """Send messages to OpenAI chat and return assistant reply text or error."""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_tokens=800,
            temperature=0.2,
        )
        # Depending on client library shape, access response text accordingly
        # Try common shapes: resp.choices[0].message.content or resp.choices[0].text
        if hasattr(resp, "choices") and len(resp.choices) > 0:
            choice = resp.choices[0]
            # Message may be a dict-like or an object with .content
            msg = getattr(choice, "message", None)
            if msg is not None:
                # dict-like
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if content:
                        return content, None
                else:
                    # object with attribute
                    content = getattr(msg, "content", None)
                    if content:
                        return content, None
            # Fallback: some SDKs put text on the choice itself
            text = getattr(choice, "text", None)
            if text:
                return text, None
        # Fallback for other response shapes
        return getattr(resp, "text", None), None
    except Exception as e:
        return None, f"OpenAI chat error: {e}"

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

# Initialize chat history early so audio processing can append to it
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Track last audio hash to detect new recordings
if 'last_audio_hash' not in st.session_state:
    st.session_state.last_audio_hash = None

# Voice recording section
st.subheader("Voice Order")

# Audio input widget
audio_data = st.audio_input(
    label="Click the microphone to record your order",
    help="Click to start recording, click again to stop"
)

# Process audio when new recording is available
def _send_transcription_to_chat(transcription: str):
    """Helper: append user message and send to assistant, append reply."""
    # Append user message
    st.session_state.chat_history.append({"role": "user", "content": transcription})

    # Build system/menu messages
    system_and_menu = []
    system_and_menu.append({
        "role": "system",
        "content": (
            "You are a helpful restaurant order assistant. Use the provided menu to help the user place a correct order. "
            "Ask clarifying questions if the user request is ambiguous, confirm items, sizes, quantities, and repeat a final order summary."
        ),
    })
    system_and_menu.append({"role": "system", "content": f"Menu:\n{pdf_text or ''}"})

    # Merge conversation
    messages_to_send = system_and_menu + [m for m in st.session_state.chat_history]

    with st.spinner("Assistant is replying..."):
        reply, error = send_chat_message(messages_to_send)

    if reply:
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
    else:
        st.session_state.chat_history.append({"role": "assistant", "content": f"Error: {error}"})


if audio_data is not None:
    wav_bytes = audio_data.getvalue()

    # Debug: Show audio info (optional)
    st.write(f"Audio data size: {len(wav_bytes)} bytes")
    st.write(f"Audio data type: {type(wav_bytes)}")

    if wav_bytes:
        # Compute hash to detect new recordings
        h = hashlib.md5(wav_bytes).hexdigest()
        if h != st.session_state.last_audio_hash:
            # New recording detected
            with st.spinner("Processing your audio..."):
                text, error = transcribe_audio_with_whisper(wav_bytes)

            if text:
                st.success("✅ Audio transcribed successfully!")
                st.session_state.transcribed_text = text
                # Prevent re-sending same transcription multiple times
                last = st.session_state.get("last_transcription_sent", None)
                if last != text:
                    _send_transcription_to_chat(text)
                    st.session_state.last_transcription_sent = text

                st.session_state.last_audio_hash = h
                st.session_state.audio_processed = True
            else:
                st.error(f"❌ Transcription failed: {error}")

# Reset flag when audio is cleared
elif audio_data is None and st.session_state.audio_processed:
    # Reset processed flags and last audio hash when user clears audio
    st.session_state.audio_processed = False
    st.session_state.last_audio_hash = None

# Display transcribed text
if st.session_state.transcribed_text:
    st.subheader("Your Order")
    st.text_area("", value=st.session_state.transcribed_text, height=100, disabled=True)


# Chat with assistant to finalize order
st.subheader("Chat to finalize your order")

# Initialize chat history in session state as list of messages (role/content)
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# If we have a transcription and no messages yet, seed the chat
if st.session_state.transcribed_text and not st.session_state.chat_history:
    initial_msgs = build_initial_messages(pdf_text or "", st.session_state.transcribed_text)
    # Add the initial user message to history (we'll keep system messages out of displayed history)
    # system/menu messages are managed when sending to the model
    st.session_state.chat_history.append({"role": "user", "content": st.session_state.transcribed_text})

# Render existing chat messages
for msg in st.session_state.chat_history:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    else:
        st.markdown(f"**Assistant:** {msg['content']}")

# Input box for user to send a message
user_input = st.text_input("Message to assistant", key="chat_input")

if st.button("Send") and user_input:
    # Append user message locally
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # Build messages to send: system/menu + all visible conversation
    system_and_menu = []
    system_and_menu.append({
        "role": "system",
        "content": (
            "You are a helpful restaurant order assistant. Use the provided menu to help the user place a correct order. "
            "Ask clarifying questions if the user request is ambiguous, confirm items, sizes, quantities, and repeat a final order summary."
        ),
    })
    system_and_menu.append({"role": "system", "content": f"Menu:\n{pdf_text or ''}"})

    # Merge conversation
    messages_to_send = system_and_menu + [m for m in st.session_state.chat_history]

    with st.spinner("Waiting for assistant..."):
        reply, error = send_chat_message(messages_to_send)

    if reply:
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        # Clear the input box (Streamlit will rerun after the button click finishes)
        st.session_state.chat_input = ""
    else:
        st.error(f"Assistant error: {error}")
