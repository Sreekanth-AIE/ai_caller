import os
import requests
import numpy as np
import tempfile
import time
import logging
from typing import Optional, Union, Dict, Any
from dataclasses import dataclass
import dotenv
import scipy.io.wavfile as wav
from enum import Enum

# Load environment variables
dotenv.load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WhisperModel(Enum):
    DISTIL_LARGE_V3 = "distil-whisper-large-v3-en"
    WHISPER_LARGE_V3 = "whisper-large-v3"

@dataclass
class STTConfig:
    model: WhisperModel = WhisperModel.DISTIL_LARGE_V3
    language: str = "en"
    response_format: str = "verbose_json"  # text, json, verbose_json
    temperature: float = 0.0
    max_retries: int = 3
    timeout_seconds: int = 30
    chunk_duration_seconds: float = 5.0  # For streaming

@dataclass
class TranscriptionResult:
    text: str
    confidence: float
    duration: float
    processing_time: float
    segments: list = None
    language: str = None
    
    def __str__(self):
        return f"Text: '{self.text}' (confidence: {self.confidence:.2f}, duration: {self.duration:.2f}s, processed in: {self.processing_time:.2f}s)"

class GroqSTTProcessor:
    """
    Speech-to-Text processor using Groq's Whisper models.
    Optimized for real-time telephony applications.
    """
    
    def __init__(self, config: STTConfig = None):
        self.config = config or STTConfig()
        self.api_key = os.environ.get("GROQ")
        
        if not self.api_key:
            raise ValueError("GROQ API key not found. Set GROQ environment variable.")
        
        self.base_url = "https://api.groq.com/openai/v1/audio/transcriptions"
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}"
        })
        
        # Performance tracking
        self.transcription_times = []
        self.success_count = 0
        self.error_count = 0
        
        logger.info(f"Initialized Groq STT with model: {self.config.model.value}")
    
    def _prepare_audio_data(self, audio_data: Union[np.ndarray, bytes], sample_rate: int = 16000) -> bytes:
        """Convert audio data to WAV bytes format"""
        if isinstance(audio_data, np.ndarray):
            # Convert numpy array to WAV bytes
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_path = temp_file.name
                
            # Ensure audio is in the right format
            if audio_data.dtype != np.int16:
                # Convert float32 to int16
                if audio_data.dtype == np.float32 or audio_data.dtype == np.float64:
                    audio_data = (audio_data * 32767).astype(np.int16)
                else:
                    audio_data = audio_data.astype(np.int16)
            
            # Write WAV file
            wav.write(temp_path, sample_rate, audio_data)
            
            # Read back as bytes
            with open(temp_path, 'rb') as f:
                wav_bytes = f.read()
            
            # Clean up
            os.unlink(temp_path)
            return wav_bytes
        
        elif isinstance(audio_data, bytes):
            return audio_data
        else:
            raise ValueError(f"Unsupported audio data type: {type(audio_data)}")
    
    def _make_transcription_request(self, audio_bytes: bytes) -> Dict[str, Any]:
        """Make the actual API request to Groq"""
        # Create temporary file for the request
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name
        
        try:
            with open(temp_path, 'rb') as audio_file:
                files = {
                    'file': ('audio.wav', audio_file, 'audio/wav')
                }
                
                data = {
                    'model': self.config.model.value,
                    'language': self.config.language,
                    'response_format': self.config.response_format,
                    'temperature': self.config.temperature
                }
                
                start_time = time.time()
                response = self.session.post(
                    self.base_url,
                    files=files,
                    data=data,
                    timeout=self.config.timeout_seconds
                )
                processing_time = time.time() - start_time
                
                if response.status_code == 200:
                    if self.config.response_format == 'text':
                        return {
                            'text': response.text.strip(),
                            'processing_time': processing_time
                        }
                    else:
                        result = response.json()
                        result['processing_time'] = processing_time
                        return result
                else:
                    error_detail = response.text
                    try:
                        error_json = response.json()
                        error_detail = error_json.get('error', {}).get('message', error_detail)
                    except:
                        pass
                    
                    raise Exception(f"API Error {response.status_code}: {error_detail}")
                    
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def transcribe_audio(self, audio_data: Union[np.ndarray, bytes], sample_rate: int = 16000) -> TranscriptionResult:
        """
        Transcribe audio data to text.
        
        Args:
            audio_data: Audio as numpy array or bytes
            sample_rate: Sample rate of the audio
            
        Returns:
            TranscriptionResult with text and metadata
        """
        start_time = time.time()
        
        try:
            # Prepare audio data
            audio_bytes = self._prepare_audio_data(audio_data, sample_rate)
            
            # Validate audio size
            if len(audio_bytes) < 1000:  # Very small file
                logger.warning("Audio data is very small, may not contain speech")
            
            # Attempt transcription with retries
            last_error = None
            for attempt in range(self.config.max_retries):
                try:
                    response_data = self._make_transcription_request(audio_bytes)
                    
                    # Parse response based on format
                    if self.config.response_format == 'text':
                        text = response_data['text']
                        result = TranscriptionResult(
                            text=text,
                            confidence=1.0,  # Not provided in text format
                            duration=len(audio_bytes) / sample_rate / 2,  # Rough estimate
                            processing_time=response_data['processing_time'],
                            language=self.config.language
                        )
                    else:
                        # JSON or verbose JSON format
                        text = response_data.get('text', '')
                        segments = response_data.get('segments', [])
                        
                        # Calculate average confidence from segments
                        confidence = 1.0
                        if segments:
                            confidences = [seg.get('no_speech_prob', 0.0) for seg in segments]
                            confidence = 1.0 - (sum(confidences) / len(confidences))
                        
                        result = TranscriptionResult(
                            text=text,
                            confidence=confidence,
                            duration=response_data.get('duration', 0.0),
                            processing_time=response_data['processing_time'],
                            segments=segments,
                            language=response_data.get('language', self.config.language)
                        )
                    
                    # Success tracking
                    self.success_count += 1
                    self.transcription_times.append(response_data['processing_time'])
                    
                    logger.debug(f"Transcription successful: {result}")
                    return result
                    
                except Exception as e:
                    last_error = e
                    logger.warning(f"Transcription attempt {attempt + 1} failed: {e}")
                    if attempt < self.config.max_retries - 1:
                        time.sleep(0.5 * (attempt + 1))  # Exponential backoff
            
            # All retries failed
            self.error_count += 1
            raise Exception(f"Transcription failed after {self.config.max_retries} attempts. Last error: {last_error}")
            
        except Exception as e:
            self.error_count += 1
            total_time = time.time() - start_time
            
            # Return empty result with error info
            logger.error(f"STT processing failed: {e}")
            return TranscriptionResult(
                text="",
                confidence=0.0,
                duration=0.0,
                processing_time=total_time
            )
    
    def transcribe_file(self, file_path: str) -> TranscriptionResult:
        """Transcribe audio from file"""
        try:
            with open(file_path, 'rb') as f:
                audio_bytes = f.read()
            return self.transcribe_audio(audio_bytes)
        except Exception as e:
            logger.error(f"Failed to transcribe file {file_path}: {e}")
            return TranscriptionResult(
                text="",
                confidence=0.0,
                duration=0.0,
                processing_time=0.0
            )
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        if not self.transcription_times:
            return {
                "total_requests": self.success_count + self.error_count,
                "success_rate": 0.0,
                "avg_processing_time": 0.0
            }
        
        return {
            "total_requests": self.success_count + self.error_count,
            "successful_requests": self.success_count,
            "failed_requests": self.error_count,
            "success_rate": self.success_count / (self.success_count + self.error_count) * 100,
            "avg_processing_time": np.mean(self.transcription_times),
            "max_processing_time": np.max(self.transcription_times),
            "min_processing_time": np.min(self.transcription_times),
            "processing_time_std": np.std(self.transcription_times)
        }
    
    def reset_stats(self):
        """Reset performance statistics"""
        self.transcription_times = []
        self.success_count = 0
        self.error_count = 0
        logger.info("Performance statistics reset")

# class StreamingSTTProcessor:
#     """
#     Streaming STT processor for real-time applications.
#     Processes audio in chunks for lower latency.
#     """
    
#     def __init__(self, config: STTConfig = None):
#         self.config = config or STTConfig()
#         self.stt_processor = GroqSTTProcessor(self.config)
#         self.audio_buffer = []
#         self.is_recording = False
#         self.sample_rate = 16000
        
#     def start_streaming(self, callback_func, device=None):
#         """Start streaming transcription"""
#         self.is_recording = True
#         self.transcription_callback = callback_func
        
#         def audio_callback(indata, frames, time, status):
#             if status:
#                 logger.warning(f"Audio callback status: {status}")
            
#             if self.is_recording:
#                 # Convert to mono if stereo
#                 if indata.shape[1] > 1:
#                     mono_audio = np.mean(indata, axis=1)
#                 else:
#                     mono_audio = indata[:, 0]
                
#                 self.audio_buffer.extend(mono_audio)
                
#                 # Process when buffer reaches chunk size
#                 chunk_samples = int(self.config.chunk_duration_seconds * self.sample_rate)
#                 if len(self.audio_buffer) >= chunk_samples:
#                     chunk = np.array(self.audio_buffer[:chunk_samples])
#                     self.audio_buffer = self.audio_buffer[chunk_samples:]
                    
#                     # Transcribe chunk asynchronously
#                     self._process_chunk_async(chunk)
        
#         # Start audio stream
#         self.stream = sd.InputStream(
#             callback=audio_callback,
#             channels=1,
#             samplerate=self.sample_rate,
#             device=device,
#             dtype=np.float32
#         )
#         self.stream.start()
#         logger.info("Streaming STT started")
    
#     def stop_streaming(self):
#         """Stop streaming transcription"""
#         self.is_recording = False
#         if hasattr(self, 'stream'):
#             self.stream.stop()
#             self.stream.close()
        
#         # Process remaining buffer
#         if self.audio_buffer:
#             chunk = np.array(self.audio_buffer)
#             self.audio_buffer = []
#             self._process_chunk_async(chunk)
        
#         logger.info("Streaming STT stopped")
    
#     def _process_chunk_async(self, audio_chunk):
#         """Process audio chunk asynchronously"""
#         import threading
        
#         def process():
#             try:
#                 result = self.stt_processor.transcribe_audio(audio_chunk, self.sample_rate)
#                 if result.text.strip() and self.transcription_callback:
#                     self.transcription_callback(result)
#             except Exception as e:
#                 logger.error(f"Error processing audio chunk: {e}")
        
#         thread = threading.Thread(target=process, daemon=True)
#         thread.start()

# Test and demonstration code
# if __name__ == "__main__":
#     print("🎤 Groq STT Processor Test")
#     print("=" * 50)
    
#     # Test different configurations
#     configs = [
#         STTConfig(model=WhisperModel.DISTIL_LARGE_V3, response_format="text"),
#         STTConfig(model=WhisperModel.DISTIL_LARGE_V3, response_format="verbose_json"),
#     ]
    
#     for i, config in enumerate(configs):
#         print(f"\n📋 Test {i+1}: {config.model.value} with {config.response_format} format")
        
#         try:
#             # Create processor
#             stt = GroqSTTProcessor(config)
            
#             # List available audio devices
#             print("\nAvailable Audio Input Devices:")
#             devices = sd.query_devices()
#             input_devices = []
            
#             for idx, device in enumerate(devices):
#                 if device['max_input_channels'] > 0:
#                     input_devices.append(idx)
#                     print(f"  [{idx}]: {device['name']}")
            
#             if not input_devices:
#                 print("❌ No input devices found!")
#                 continue
            
#             # Device selection
#             try:
#                 device_id = int(input("Select input device: "))
#                 if device_id not in input_devices:
#                     device_id = input_devices[0]
#                     print(f"Invalid selection, using device {device_id}")
#             except (ValueError, KeyboardInterrupt):
#                 device_id = input_devices[0]
#                 print(f"Using default device {device_id}")
            
#             # Record test audio
#             print(f"\n🎙️  Recording 5 seconds of audio from device {device_id}...")
#             print("Say something like: 'Hello, I need help with my billing account'")
            
#             sample_rate = 16000
#             duration = 5
            
#             print("Recording in 3... 2... 1...")
#             recording = sd.rec(
#                 int(duration * sample_rate),
#                 samplerate=sample_rate,
#                 channels=1,
#                 dtype=np.float32,
#                 device=device_id
#             )
            
#             for j in range(duration, 0, -1):
#                 print(f"Recording... {j} seconds remaining", end="\r")
#                 time.sleep(1)
            
#             print("\n✅ Recording complete!")
#             sd.wait()
            
#             # Test transcription
#             print("🔄 Processing with Groq STT...")
#             result = stt.transcribe_audio(recording[:, 0], sample_rate)
            
#             print(f"\n📝 Transcription Result:")
#             print(f"   Text: '{result.text}'")
#             print(f"   Confidence: {result.confidence:.2f}")
#             print(f"   Duration: {result.duration:.2f}s")
#             print(f"   Processing Time: {result.processing_time:.2f}s")
            
#             if result.segments:
#                 print(f"   Segments: {len(result.segments)}")
#                 for idx, segment in enumerate(result.segments[:3]):  # Show first 3 segments
#                     print(f"     [{idx+1}] {segment.get('start', 0):.1f}s-{segment.get('end', 0):.1f}s: '{segment.get('text', '')}'")
            
#             # Performance stats
#             stats = stt.get_performance_stats()
#             print(f"\n📊 Performance Stats:")
#             print(f"   Success Rate: {stats['success_rate']:.1f}%")
#             print(f"   Avg Processing Time: {stats['avg_processing_time']:.2f}s")
            
#             # Quality assessment
#             if result.text.strip():
#                 print("✅ SUCCESS: Audio successfully transcribed")
#                 if result.processing_time < 2.0:
#                     print("⚡ EXCELLENT: Fast processing time")
#                 elif result.processing_time < 5.0:
#                     print("👍 GOOD: Acceptable processing time")
#                 else:
#                     print("⚠️  SLOW: Processing time may be too high for real-time")
#             else:
#                 print("❌ FAILED: No transcription generated")
            
#         except Exception as e:
#             print(f"❌ Error in test {i+1}: {e}")
        
#         print("-" * 50)
    
    # Test streaming mode
    # print("\n🌊 Testing Streaming STT Mode")
    # try:
    #     streaming_config = STTConfig(
    #         chunk_duration_seconds=3.0,
    #         response_format="text"
    #     )
        
    #     streaming_stt = StreamingSTTProcessor(streaming_config)
        
    #     # Callback for streaming results
    #     transcription_results = []
    #     def transcription_callback(result):
    #         print(f"\n🔴 LIVE: '{result.text}' (confidence: {result.confidence:.2f})")
    #         transcription_results.append(result)
        
    #     print("Starting streaming transcription for 15 seconds...")
    #     print("Speak continuously and see real-time results!")
        
    #     # Select device again
    #     if input_devices:
    #         device_id = input_devices[0]
            
    #     streaming_stt.start_streaming(transcription_callback, device=device_id)
        
    #     # Run streaming for 15 seconds
    #     start_time = time.time()
    #     while time.time() - start_time < 15:
    #         remaining = 15 - int(time.time() - start_time)
    #         print(f"\rStreaming... {remaining} seconds remaining", end="")
    #         time.sleep(1)
        
    #     streaming_stt.stop_streaming()
        
    #     print(f"\n✅ Streaming test complete!")
    #     print(f"📊 Captured {len(transcription_results)} transcription chunks")
        
    #     if transcription_results:
    #         total_text = " ".join([r.text for r in transcription_results if r.text.strip()])
    #         avg_confidence = np.mean([r.confidence for r in transcription_results])
    #         avg_processing_time = np.mean([r.processing_time for r in transcription_results])
            
    #         print(f"📝 Combined Text: '{total_text}'")
    #         print(f"📈 Avg Confidence: {avg_confidence:.2f}")
    #         print(f"⚡ Avg Processing Time: {avg_processing_time:.2f}s")
        
    # except Exception as e:
    #     print(f"❌ Streaming test failed: {e}")
    
    print("\n🏁 STT Testing Complete!")