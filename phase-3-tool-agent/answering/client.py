"""Create the Gemini client from the key in .env."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai


def make_client() -> genai.Client:
    load_dotenv(Path(__file__).parent.parent / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")
    return genai.Client(api_key=api_key)
