from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI()
audio_file= open("myrec.m4a", "rb")

transcription = client.audio.transcriptions.create(
    model="whisper-1", 
    file=audio_file
)

print(transcription.text)