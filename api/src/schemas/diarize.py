"""Pydantic schemas for the diarize API contract."""

from pydantic import BaseModel, Field


class DiarizeSpeakerSegment(BaseModel):
    start_s: float
    end_s: float
    speaker: str


class DiarizeResponse(BaseModel):
    video_id: str
    speakers: list[str]
    segments: list[DiarizeSpeakerSegment]
    skipped: bool = False
    diarization_path: str = ""
    transcription_path: str = ""
    num_segments: int = 0
    num_speakers: int = 0
    speaker_wavs: dict[str, str] = Field(default_factory=dict)
