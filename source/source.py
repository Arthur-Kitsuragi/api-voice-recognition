import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
from fastapi import HTTPException
from typing import List, Tuple, Optional, Any

class WhisperAudioTranscriber():
    """
    Wrapper for OpenAI Whisper model for automatic speech recognition.

    Attributes:
        model_name (str): Hugging Face model identifier.
        device (str): Device for model inference ("cuda", "mps", or "cpu").
        torch_dtype (torch.dtype): Data type for tensors.
        model: Hugging Face AutoModelForSpeechSeq2Seq instance.
        processor: Hugging Face processor (AutoProcessor) instance.
        pipe: Hugging Face pipeline for speech recognition.
    """
    def __init__(self, model_name="openai/whisper-large-v3-turbo"):
        if torch.cuda.is_available():
            self.device = "cuda:0"
            self.torch_dtype = torch.float16
        elif torch.backends.mps.is_available():
            self.device = "mps"
            self.torch_dtype = torch.float16
        else:
            self.device = "cpu"
            self.torch_dtype = torch.float32

        try:
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_name,
                torch_dtype=self.torch_dtype,
                low_cpu_mem_usage=True,
                use_safetensors=True,
            )
            self.model.to(self.device)

            self.processor = AutoProcessor.from_pretrained(model_name)

            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                tokenizer=self.processor.tokenizer,
                feature_extractor=self.processor.feature_extractor,
                torch_dtype=self.torch_dtype,
                device=self.device,
                return_timestamps=True,
                generate_kwargs={"max_new_tokens": 400},
                chunk_length_s=5,
                stride_length_s=(1, 1),
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"whisper inference failed: {str(e)}")

    def transcribe(self, audio_path: str) -> Tuple[str, List[dict]]:
        """
        Transcribe audio file into text with timestamps for each segment.

        Args:
            audio_path (str): Path to audio file.

        Returns:
            Tuple[str, List[dict]]: 
                - Full transcription text
                - List of chunk dictionaries with 'timestamp' and 'text'

        Raises:
            HTTPException: If transcription fails.
        """
        try:
            result = self.pipe(audio_path)
            transcription = result['text']
            timestamps = result['chunks']
            return transcription, timestamps
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"whisper inference failed: {str(e)}")

class PyannoteDiarizer:
    """
    Wrapper for Pyannote speaker diarization pipeline.

    Attributes:
        hf_token (str): Hugging Face authentication token.
        pipeline (Pipeline): Pyannote Pipeline object.
        device (torch.device): Device for inference.
    """
    def __init__(self, hf_token: str):
        try:
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=hf_token
            )
            self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
            self.pipeline.to(self.device)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"speaker-diarization failed: {str(e)}")

    def diarize(self, audio_path: str) -> Any:
        """
        Run speaker diarization on the given audio file.

        Args:
            audio_path (str): Path to audio file.

        Returns:
            Any: Pyannote diarization annotation object.

        Raises:
            HTTPException: If diarization fails.
        """
        if self.pipeline is None:
            return None
        try:
            with ProgressHook() as hook:
                diarization = self.pipeline(audio_path, hook=hook)
                print(type(diarization))
                return diarization
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"speaker-diarization failed: {str(e)}")

class SpeakerAligner():
    """
    Aligns transcription chunks with speaker segments from diarization.

    Methods:
        align(transcription, timestamps, diarization): Aligns transcription with speakers.
        find_best_match(diarization, start_time, end_time): Find speaker segment with max overlap.
        merge_consecutive_segments(segments): Merge consecutive segments for the same speaker.
        get_last_segment(annotation): Returns last segment of diarization.
    """
    def align(self, transcription, timestamps, diarization) -> List[Tuple[str, float, float, str]]:
        speaker_transcriptions = []

        last_diarization_end = self.get_last_segment(diarization).end

        for chunk in timestamps:
            chunk_start = chunk['timestamp'][0]
            chunk_end = chunk['timestamp'][1]
            segment_text = chunk['text']

            if chunk_end is None:
                chunk_end = last_diarization_end if last_diarization_end is not None else chunk_start

            best_match = self.find_best_match(diarization, chunk_start, chunk_end)
            if best_match:
                speaker = best_match[2]
                speaker_transcriptions.append((speaker, chunk_start, chunk_end, segment_text))

        speaker_transcriptions = self.merge_consecutive_segments(speaker_transcriptions)
        return speaker_transcriptions

    def find_best_match(self, diarization, start_time, end_time) -> Optional[Tuple[float, float, str]]:
        """
        Find the diarization segment that overlaps most with given time range.

        Args:
            diarization (Any): Pyannote diarization annotation.
            start_time (float): Chunk start time.
            end_time (float): Chunk end time.

        Returns:
            Optional[Tuple[float, float, str]]: (start, end, speaker) or None if no match.
        """
        best_match = None
        max_intersection = 0

        for turn, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True):
            turn_start = turn.start
            turn_end = turn.end

            intersection_start = max(start_time, turn_start)
            intersection_end = min(end_time, turn_end)

            if intersection_start < intersection_end:
                intersection_length = intersection_end - intersection_start
                if intersection_length > max_intersection:
                    max_intersection = intersection_length
                    best_match = (turn_start, turn_end, speaker)

        return best_match

    def merge_consecutive_segments(self, segments) -> List[Tuple[str, float, float, str]]:
        """
        Merge consecutive transcription segments with the same speaker.

        Args:
            segments (List[Tuple[str, float, float, str]]): List of speaker-aligned segments.

        Returns:
            List[Tuple[str, float, float, str]]: Merged segments.
        """
        merged_segments = []
        previous_segment = None

        for segment in segments:
            if previous_segment is None:
                previous_segment = segment
            else:
                if segment[0] == previous_segment[0]:
                    previous_segment = (
                        previous_segment[0],
                        previous_segment[1],
                        segment[2],
                        previous_segment[3] + segment[3]
                    )
                else:
                    merged_segments.append(previous_segment)
                    previous_segment = segment

        if previous_segment:
            merged_segments.append(previous_segment)

        return merged_segments

    def get_last_segment(self, annotation) -> Optional[Any]:
        """
        Get the last segment from the diarization annotation.

        Args:
            annotation (Any): Pyannote diarization annotation.

        Returns:
            Optional[Any]: Last segment or None if no segments.
        """
        last_segment = None
        for segment in annotation.speaker_diarization.itersegments():
            last_segment = segment
        return last_segment
