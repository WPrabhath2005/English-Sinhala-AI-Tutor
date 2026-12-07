from google.adk.agents import Agent
from pydantic import BaseModel, Field
from typing import List, Optional

class MeaningDetail(BaseModel):
    sinhala_meaning: str = Field(description="Common Sinhala meaning")
    part_of_speech: str = Field(description="Noun, Verb, Adjective, etc.")
    english_sentence: str = Field(description="One simple English example sentence")

class WordAnalysisOutput(BaseModel):
    word: str = Field(description="The input English word")
    phonetic: str = Field(description="IPA phonetic transcription, e.g. /ɪnˈhæns/")
    meanings: List[MeaningDetail] = Field(description="Top 2-3 most common Sinhala meanings with English sentences")
    synonyms: List[str] = Field(description="3-5 suitable English synonyms")
    professional_alternatives: Optional[List[str]] = Field(description="Formal or professional synonyms if available")

root_agent = Agent(
    name="english_learning_assistant",
    model="gemini-3.5-flash-lite",
    description="Fast English-Sinhala vocabulary tutor.",
    instruction="""
    For the given English word, return concise, accurate JSON:
    1. IPA phonetic pronunciation.
    2. Top 2 to 3 most common Sinhala meanings. CRITICAL: For 'sinhala_meaning', output ONLY pure Sinhala Unicode characters (U+0D80–U+0DFF). Never include English, Hebrew, Arabic, or any other language scripts. Each meaning must have ONE simple English example sentence.
    3. 3 to 5 English synonyms.
    4. Formal/professional alternatives if applicable.
    """,
    output_schema=WordAnalysisOutput,
)