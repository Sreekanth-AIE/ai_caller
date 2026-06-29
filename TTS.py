import os
import requests
import tempfile
import time
import logging
import io
import subprocess
import platform
from typing import Optional, Union, Dict, Any, List
from dataclasses import dataclass
from enum import Enum
import dotenv
import json
import numpy as np

# Load environment variables
dotenv.load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GroqTTSModel(Enum):
    PLAYAI_TTS = "playai-tts"  # Standard model with 19 English voices
   
class VoiceType(Enum):
    # Female voices
    ARISTA = "Arista-PlayAI"
    CELESTE = "Celeste-PlayAI"  # Popular female choice
    CHEYENNE = "Cheyenne-PlayAI" 
    DEEDEE = "Deedee-PlayAI"
    GAIL = "Gail-PlayAI"
 
class AudioFormat(Enum):
    MP3 = "mp3"
    WAV = "wav"
    FLAC = "flac"
    OGG = "ogg"

@dataclass
class TTSConfig:
    model: GroqTTSModel = GroqTTSModel.PLAYAI_TTS
    voice: VoiceType = VoiceType.CHEYENNE  # Default to female voice
    response_format: AudioFormat = AudioFormat.MP3
    speed: float = 1.0  # 0.25 to 4.0
    temperature: float = 0.7  # For dialog model (0.0 to 1.0)
    max_retries: int = 3
    timeout_seconds: int = 30
    conversation_context: bool = False  # For dialog model

@dataclass
class TTSResult:
    audio_data: bytes
    text: str
    processing_time: float
    audio_duration: float
    voice_used: str
    format: str
    file_size: int
    
    def __str__(self):
        return f"Generated '{self.text[:50]}...' in {self.processing_time:.2f}s ({self.file_size} bytes, {self.audio_duration:.1f}s duration)"

class GroqTTSProcessor:
    """
    Text-to-Speech processor using Groq's PlayAI models.
    Supports standard TTS and advanced conversational Dialog model.
    """
    
    def __init__(self, config: TTSConfig = None):
        self.config = config or TTSConfig()
        self.api_key = os.environ.get("GROQ")
        
        if not self.api_key:
            raise ValueError("GROQ API key not found. Set GROQ environment variable.")
        
        self.base_url = "https://api.groq.com/openai/v1/audio/speech"
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })
        
        # Performance tracking
        self.generation_times = []
        self.success_count = 0
        self.error_count = 0
        
        # Conversation context for Dialog model
        self.conversation_history: List[str] = []
        
        logger.info(f"Initialized Groq TTS with model: {self.config.model.value}, voice: {self.config.voice.value}")
    
    def _prepare_request_payload(self, text: str) -> Dict[str, Any]:
        """Prepare the request payload for TTS API"""
        payload = {
            "model": self.config.model.value,
            "input": text,
            "voice": self.config.voice.value,
            "response_format": self.config.response_format.value,
            "speed": self.config.speed
        }
        
        return payload
    
    def _make_tts_request(self, text: str) -> tuple[bytes, float]:
        """Make the actual API request to Groq TTS"""
        payload = self._prepare_request_payload(text)
        
        start_time = time.time()
        response = self.session.post(
            self.base_url,
            json=payload,
            timeout=self.config.timeout_seconds
        )
        processing_time = time.time() - start_time
        
        if response.status_code == 200:
            return response.content, processing_time
        else:
            error_detail = response.text
            try:
                error_json = response.json()
                error_detail = error_json.get('error', {}).get('message', error_detail)
            except Exception:
                pass
            
            raise Exception(f"TTS API Error {response.status_code}: {error_detail}")
    
    def generate_speech(self, text: str, save_path: Optional[str] = None) -> TTSResult:
        """
        Generate speech from text.
        
        Args:
            text: Text to convert to speech
            save_path: Optional path to save audio file
            
        Returns:
            TTSResult with audio data and metadata
        """
        if not text.strip():
            raise ValueError("Input text cannot be empty")
        
        start_time = time.time()
        
        try:
            # Attempt generation with retries
            last_error = None
            for attempt in range(self.config.max_retries):
                try:
                    audio_data, processing_time = self._make_tts_request(text)
                    
                    # Estimate audio duration (rough calculation)
                    # Average speaking rate is about 150-200 words per minute
                    word_count = len(text.split())
                    estimated_duration = (word_count / 180) * 60 / self.config.speed  # 180 WPM average
                    
                    result = TTSResult(
                        audio_data=audio_data,
                        text=text,
                        processing_time=processing_time,
                        audio_duration=estimated_duration,
                        voice_used=self.config.voice.value,
                        format=self.config.response_format.value,
                        file_size=len(audio_data)
                    )
                    
                    # Save to file if requested
                    if save_path:
                        with open(save_path, 'wb') as f:
                            f.write(audio_data)
                        logger.info(f"Audio saved to: {save_path}")
                    
                    # Success tracking
                    self.success_count += 1
                    self.generation_times.append(processing_time)
                    
                    logger.debug(f"TTS generation successful: {result}")
                    return result
                    
                except Exception as e:
                    last_error = e
                    logger.warning(f"TTS attempt {attempt + 1} failed: {e}")
                    if attempt < self.config.max_retries - 1:
                        time.sleep(0.5 * (attempt + 1))  # Exponential backoff
            
            # All retries failed
            self.error_count += 1
            raise Exception(f"TTS generation failed after {self.config.max_retries} attempts. Last error: {last_error}")
            
        except Exception as e:
            self.error_count += 1
            total_time = time.time() - start_time
            logger.error(f"TTS processing failed: {e}, time elapsed: {total_time:.2f}s")
            raise
    
    # def play_audio(self, audio_data: bytes, volume: float = 0.8) -> bool:
    #     """Play audio using soundfile + sounddevice"""
    #     try:
    #         # Create a temporary file to load the audio
    #         with tempfile.NamedTemporaryFile(suffix=f".{self.config.response_format.value}", delete=False) as temp_file:
    #             temp_file.write(audio_data)
    #             temp_path = temp_file.name
            
    #         try:
    #             # Load audio file using soundfile
    #             data, sample_rate = sf.read(temp_path)
                
    #             # Convert to numpy array if needed and ensure it's in the right format
    #             if len(data.shape) == 1:
    #                 # Mono audio
    #                 audio_array = data
    #             else:
    #                 # Stereo audio - use both channels
    #                 audio_array = data
                
    #             # Apply volume scaling
    #             audio_array = audio_array * volume
                
    #             # Ensure audio is in the correct range [-1, 1]
    #             audio_array = np.clip(audio_array, -1.0, 1.0)
                
    #             # Play audio using sounddevice
    #             logger.info(f"Playing audio: {len(audio_array)} samples at {sample_rate} Hz")
    #             sd.play(audio_array, sample_rate)
                
    #             # Wait for playback to finish
    #             sd.wait()
                
    #             logger.info("Audio playback completed")
    #             return True
                
    #         finally:
    #             # Clean up temporary file
    #             try:
    #                 os.unlink(temp_path)
    #             except Exception as cleanup_error:
    #                 logger.warning(f"Failed to cleanup temp file: {cleanup_error}")
            
    #     except Exception as e:
    #         logger.error(f"Error playing audio: {e}")
    #         return False
    
    def speak_text(self, text: str, play_immediately: bool = True, volume: float = 0.8) -> TTSResult:
        """Generate and optionally play speech in one call"""
        result = self.generate_speech(text)
        
        if play_immediately:
            self.play_audio(result.audio_data, volume)
        
        return result
    
    def set_voice(self, voice: VoiceType):
        """Change the voice for the TTS processor"""
        self.config.voice = voice
        logger.info(f"Voice changed to: {voice.value}")
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        if not self.generation_times:
            return {
                "total_requests": self.success_count + self.error_count,
                "success_rate": 0.0,
                "avg_generation_time": 0.0
            }
        
        return {
            "total_requests": self.success_count + self.error_count,
            "successful_requests": self.success_count,
            "failed_requests": self.error_count,
            "success_rate": self.success_count / (self.success_count + self.error_count) * 100,
            "avg_generation_time": sum(self.generation_times) / len(self.generation_times),
            "max_generation_time": max(self.generation_times),
            "min_generation_time": min(self.generation_times),
            "generation_time_std": (sum((x - sum(self.generation_times) / len(self.generation_times))**2 for x in self.generation_times) / len(self.generation_times))**0.5
        }

# class SystemTTSFallback:
#     """Fallback TTS using system capabilities"""
    
#     @staticmethod
#     def speak_text_system(text: str) -> bool:
#         """Use system TTS as fallback"""
#         try:
#             if platform.system() == "Windows":
#                 # Use Windows SAPI
#                 ps_script = f'Add-Type -AssemblyName System.Speech; $synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer; $synthesizer.Speak("{text}"); $synthesizer.Dispose()'
#                 subprocess.run(["powershell", "-Command", ps_script], check=True)
#                 return True
#             elif platform.system() == "Darwin":  # macOS
#                 subprocess.run(["say", text], check=True)
#                 return True
#             elif platform.system() == "Linux":
#                 subprocess.run(["espeak", text], check=True)
#                 return True
#         except Exception as e:
#             logger.error(f"System TTS failed: {e}")
#         return False

# Test and demonstration code
# if __name__ == "__main__":
    # print("🔊 Groq TTS Processor Test (soundfile + sounddevice)")
    # print("=" * 70)
    
    # # Check audio device availability
    # try:
    #     print(f"🎵 Available audio devices:")
    #     print(sd.query_devices())
    #     print(f"🔊 Default device: {sd.query_devices(kind='output')['name']}")
    # except Exception as e:
    #     print(f"⚠️ Audio device check failed: {e}")
    
    # # Test different models and voices
    # test_text = "Hello! I'm testing the Groq text-to-speech system with soundfile and sounddevice. How does this sound to you?"
    
    # test_configs = [
    #     # Female voices test
    #     TTSConfig(model=GroqTTSModel.PLAYAI_TTS, voice=VoiceType.ARISTA, response_format=AudioFormat.WAV),
    #     TTSConfig(model=GroqTTSModel.PLAYAI_TTS, voice=VoiceType.CHEYENNE, response_format=AudioFormat.MP3),
    # ]
    
    # for i, config in enumerate(test_configs):
    #     print(f"\n🎤 Test {i+1}: {config.model.value} with {config.voice.value}")
    #     print(f"   Format: {config.response_format.value}")
        
    #     try:
    #         # Create TTS processor
    #         tts = GroqTTSProcessor(config)
            
    #         # Test basic generation
    #         print(f"🔄 Generating: '{test_text[:50]}...'")
    #         result = tts.generate_speech(test_text, save_path=f"test_audio_{i+1}.{config.response_format.value}")
            
    #         print(f"✅ Generated successfully!")
    #         print(f"   📊 Stats: {result}")
    #         print(f"   ⚡ Processing time: {result.processing_time:.2f}s")
    #         print(f"   🔊 Estimated duration: {result.audio_duration:.1f}s")
    #         print(f"   💾 File size: {result.file_size:,} bytes")
            
    #         # Test playback
    #         user_input = input("   🎵 Play audio? (y/n): ").lower().strip()
    #         if user_input == 'y':
    #             print("   🔊 Playing audio with sounddevice...")
    #             success = tts.play_audio(result.audio_data)
    #             if success:
    #                 print("   ✅ Playback completed")
    #             else:
    #                 print("   ❌ Playback failed")
            
    #         # Performance stats
    #         stats = tts.get_performance_stats()
    #         print(f"\n   📈 Performance Stats:")
    #         print(f"      Success Rate: {stats['success_rate']:.1f}%")
    #         print(f"      Avg Generation Time: {stats['avg_generation_time']:.3f}s")
            
    #     except Exception as e:
    #         print(f"   ❌ Error in test {i+1}: {e}")
            
    #     print("-" * 70)
    
    # # Interactive voice testing
    # print("\n🎙️ Interactive Voice Testing")
    # print("Test different voices with your own text!")
    
    # # Show available female voices
    # female_voices = [
    #     (VoiceType.CELESTE, "Celeste - Professional female voice"),
    #     (VoiceType.ARISTA, "Arista - Warm female voice"),
    #     (VoiceType.CHEYENNE, "Cheyenne - Clear female voice"),
    #     (VoiceType.DEEDEE, "Deedee - Friendly female voice"),
    #     (VoiceType.GAIL, "Gail - Mature female voice")
    # ]
    
    # print("\nAvailable Female Voices:")
    # for i, (voice, description) in enumerate(female_voices):
    #     print(f"  {i+1}. {description}")
    
    # try:
    #     # Voice selection
    #     voice_choice = int(input("\nSelect a female voice (1-5): ")) - 1
    #     if 0 <= voice_choice < len(female_voices):
    #         selected_voice = female_voices[voice_choice][0]
    #     else:
    #         selected_voice = VoiceType.CELESTE
    #         print("Invalid choice, using Celeste")
        
    #     selected_model = GroqTTSModel.PLAYAI_TTS
        
    #     # Create interactive TTS
    #     interactive_config = TTSConfig(
    #         model=selected_model,
    #         voice=selected_voice,
    #         conversation_context=False
    #     )
        
    #     interactive_tts = GroqTTSProcessor(interactive_config)
        
    #     print(f"\n🎤 Interactive TTS Ready!")
    #     print(f"   Model: {selected_model.value}")
    #     print(f"   Voice: {selected_voice.value}")
    #     print(f"   Audio Backend: soundfile + sounddevice")
    #     print(f"   Type your text and press Enter to hear it spoken.")
    #     print(f"   Type 'quit' to exit, 'stats' for performance info, 'voice' to change voice.")
    #     print(f"   Type 'volume' to adjust playback volume, 'devices' to list audio devices.")
        
    #     current_volume = 0.8  # Default volume
        
    #     while True:
    #         user_text = input("\n💬 Enter text: ").strip()
            
    #         if user_text.lower() == 'quit':
    #             break
    #         elif user_text.lower() == 'stats':
    #             stats = interactive_tts.get_performance_stats()
    #             print(f"\n📊 Performance Statistics:")
    #             for key, value in stats.items():
    #                 print(f"   {key}: {value}")
    #             continue
    #         elif user_text.lower() == 'voice':
    #             print("\nFemale Voices:")
    #             for i, (voice, desc) in enumerate(female_voices):
    #                 print(f"  {i+1}. {desc}")
    #             try:
    #                 new_choice = int(input("Select new voice (1-5): ")) - 1
    #                 if 0 <= new_choice < len(female_voices):
    #                     interactive_tts.set_voice(female_voices[new_choice][0])
    #                     print(f"✅ Voice changed to {female_voices[new_choice][1]}")
    #             except Exception:
    #                 print("Invalid choice, keeping current voice")
    #             continue
    #         elif user_text.lower() == 'volume':
    #             try:
    #                 new_volume = float(input(f"Enter volume (0.0-1.0, current: {current_volume}): "))
    #                 if 0.0 <= new_volume <= 1.0:
    #                     current_volume = new_volume
    #                     print(f"✅ Volume set to {current_volume}")
    #                 else:
    #                     print("Volume must be between 0.0 and 1.0")
    #             except ValueError:
    #                 print("Invalid volume value")
    #             continue
    #         elif user_text.lower() == 'devices':
    #             try:
    #                 print("\n🎵 Available Audio Devices:")
    #                 devices = sd.query_devices()
    #                 for i, device in enumerate(devices):
    #                     marker = " (DEFAULT)" if i == sd.default.device[1] else ""
    #                     print(f"  {i}: {device['name']}{marker}")
    #             except Exception as e:
    #                 print(f"Error listing devices: {e}")
    #             continue
    #         elif not user_text:
    #             continue
            
    #         try:
    #             print("🔄 Generating speech...")
    #             start_time = time.time()
                
    #             result = interactive_tts.speak_text(user_text, play_immediately=True, volume=current_volume)
                
    #             total_time = time.time() - start_time
    #             print(f"✅ Completed in {total_time:.2f}s total (generation: {result.processing_time:.2f}s)")
    #             print(f"   📝 Generated {len(result.audio_data):,} bytes for {len(user_text)} characters")
                
    #             # Calculate characters per second
    #             chars_per_second = len(user_text) / result.processing_time
    #             print(f"   ⚡ Speed: {chars_per_second:.1f} characters/second")
                
    #             if chars_per_second > 100:
    #                 print("   🚀 EXCELLENT: Very fast generation!")
    #             elif chars_per_second > 50:
    #                 print("   👍 GOOD: Fast generation")
    #             else:
    #                 print("   ⚠️ SLOW: Consider checking connection")
                
    #         except Exception as e:
    #             print(f"❌ Error: {e}")
                
    #             # Offer system fallback
    #             fallback_choice = input("Try system TTS fallback? (y/n): ").lower()
    #             if fallback_choice == 'y':
    #                 print("fuck off")
    #                 # SystemTTSFallback.speak_text_system(user_text)
    
    # except KeyboardInterrupt:
    #     print("\n\n👋 Goodbye!")
    # except Exception as e:
    #     print(f"\n❌ Interactive test error: {e}")
    
    # # Final performance summary
    # if 'interactive_tts' in locals():
    #     final_stats = interactive_tts.get_performance_stats()
    #     if final_stats['total_requests'] > 0:
    #         print(f"\n📋 Final Performance Summary:")
    #         print(f"   Total Requests: {final_stats['total_requests']}")
    #         print(f"   Success Rate: {final_stats['success_rate']:.1f}%")
    #         print(f"   Average Generation Time: {final_stats['avg_generation_time']:.3f}s")
    #         print(f"   Fastest Generation: {final_stats['min_generation_time']:.3f}s")
    #         print(f"   Slowest Generation: {final_stats['max_generation_time']:.3f}s")
    
    # print("\n🏁 TTS Testing Complete!")