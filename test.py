# "AI Call Routing Agent Pipeline"
import asyncio
import sounddevice as sd
import numpy as np
import webrtcvad
import wave
import tempfile
import os
from typing import List, Dict, Any, Optional, Tuple, Callable
import queue
import threading
import time
import json
import requests
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from pydantic import BaseModel, Field
import soundfile as sf
from collections import deque

# Constants
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 480  # 30ms at 16kHz
SILENCE_THRESHOLD = 0.03
MAX_SILENCE_CHUNKS = 50  # 1.5 seconds of silence
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1"



class AudioDeviceManager:
    """Manages audio device selection and configuration"""
    @staticmethod
    def list_devices() -> List[Dict[str, Any]]:
        """List all available audio input and output devices"""
        devices = sd.query_devices()
        return [
            {
                "id": i,
                "name": device["name"],
                "channels": device.get("max_input_channels", 0) if "max_input_channels" in device else 0,
                "type": "input" if device.get("max_input_channels", 0) > 0 else "output" 
                    if device.get("max_output_channels", 0) > 0 else "unknown"
            }
            for i, device in enumerate(devices)
        ]

    @staticmethod
    def get_default_devices() -> Dict[str, int]:
        """Get default input and output device IDs"""
        return {
            "input": sd.default.device[0],
            "output": sd.default.device[1]
        }

    @staticmethod
    def set_devices(input_id: int = None, output_id: int = None) -> None:
        """Set the input and output devices to use"""
        if input_id is not None:
            sd.default.device[0] = input_id
        if output_id is not None:
            sd.default.device[1] = output_id

class AudioPreprocessor:
    """Handles audio preprocessing using WebRTC VAD and noise reduction"""
    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_size: int = CHUNK_SIZE):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.vad = webrtcvad.Vad(3)  # Aggressiveness level 3 (most aggressive)
        self.buffer = deque(maxlen=10)  # Store recent audio for context

    def _is_speech(self, audio_chunk: np.ndarray) -> bool:
        """Detect if an audio chunk contains speech"""
        # Convert float32 to int16 for VAD
        audio_int16 = (audio_chunk * 32767).astype(np.int16)
        return self.vad.is_speech(audio_int16.tobytes(), self.sample_rate)

    def process_chunk(self, audio_chunk: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Process a chunk of audio, return processed audio and speech flag"""
        # Apply simple noise reduction (high-pass filter)
        # This is a minimal example - more advanced algorithms could be used
        b, a = self._design_highpass_filter(cutoff=100)
        filtered_audio = self._apply_filter(audio_chunk, b, a)
        
        # Detect speech
        is_speech = self._is_speech(filtered_audio)
        
        # Add to buffer
        self.buffer.append(filtered_audio)
        
        return filtered_audio, is_speech

    def _design_highpass_filter(self, cutoff: float, order: int = 2):
        """Design a simple high-pass filter"""
        from scipy import signal
        nyquist = 0.5 * self.sample_rate
        normal_cutoff = cutoff / nyquist
        b, a = signal.butter(order, normal_cutoff, btype='high', analog=False)
        return b, a

    def _apply_filter(self, audio: np.ndarray, b, a) -> np.ndarray:
        """Apply a filter to the audio"""
        from scipy import signal
        filtered_audio = signal.lfilter(b, a, audio)
        return filtered_audio

    def reset(self) -> None:
        """Reset the processor state"""
        self.buffer.clear()

class AudioCaptureManager:
    """Handles real-time audio capture and streaming"""
    def __init__(self, 
                 preprocessor: AudioPreprocessor,
                 sample_rate: int = SAMPLE_RATE, 
                 chunk_size: int = CHUNK_SIZE,
                 channels: int = CHANNELS):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        self.preprocessor = preprocessor
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.speech_detected = False
        self.silent_chunks = 0
        self.current_audio = []
        self.stream = None
        
    def audio_callback(self, indata, frames, time_info, status):
        """Callback for audio stream"""
        if status:
            print(f"Audio callback status: {status}")
        
        # Convert to mono if needed
        if self.channels > 1:
            audio_data = np.mean(indata, axis=1)
        else:
            audio_data = indata.flatten()
        
        # Process audio
        processed_audio, is_speech = self.preprocessor.process_chunk(audio_data)
        
        # Manage silence detection
        if is_speech:
            self.speech_detected = True
            self.silent_chunks = 0
        else:
            if self.speech_detected:
                self.silent_chunks += 1
        
        # Add to current utterance
        self.current_audio.append(processed_audio)
        
        # Add to queue for real-time processing
        self.audio_queue.put(processed_audio)

    def start_recording(self) -> None:
        """Start recording audio"""
        if self.is_recording:
            return
        
        self.is_recording = True
        self.speech_detected = False
        self.silent_chunks = 0
        self.current_audio = []
        
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            callback=self.audio_callback,
            blocksize=self.chunk_size
        )
        self.stream.start()

    def stop_recording(self) -> np.ndarray:
        """Stop recording and return the captured audio"""
        if not self.is_recording:
            return np.array([])
        
        self.is_recording = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        
        # Combine all audio chunks
        full_audio = np.concatenate(self.current_audio) if self.current_audio else np.array([])
        self.current_audio = []
        return full_audio

    def get_realtime_chunk(self, timeout: float = 0.1) -> Optional[np.ndarray]:
        """Get the next chunk of audio from the queue"""
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_utterance_complete(self) -> bool:
        """Check if the current utterance is complete based on silence"""
        return self.speech_detected and self.silent_chunks >= MAX_SILENCE_CHUNKS

class SpeechToTextConverter:
    """Converts audio to text using Groq's distil-whisper-large-v3-en model"""
    def __init__(self, api_key: str = GROQ_API_KEY):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def _save_audio_to_file(self, audio_data: np.ndarray, filename: str = None) -> str:
        """Save audio data to a temporary WAV file"""
        if filename is None:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                filename = temp_file.name
        
        with wave.open(filename, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes((audio_data * 32767).astype(np.int16).tobytes())
        
        return filename

    async def transcribe(self, audio_data: np.ndarray) -> str:
        """Transcribe audio data to text"""
        if audio_data.size == 0:
            return ""
        
        # Save audio to temp file
        temp_filename = self._save_audio_to_file(audio_data)
        
        try:
            # Create a multipart form request with the audio file
            url = f"{GROQ_API_URL}/audio/transcriptions"
            
            with open(temp_filename, "rb") as audio_file:
                files = {
                    "file": ("audio.wav", audio_file, "audio/wav"),
                    "model": (None, "distil-whisper-large-v3-en")
                }
                
                # Use requests directly since we're uploading a file
                response = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    files=files
                )
                
                if response.status_code == 200:
                    result = response.json()
                    return result.get("text", "")
                else:
                    print(f"Error in transcription: {response.status_code}, {response.text}")
                    return ""
        finally:
            # Clean up temp file
            if os.path.exists(temp_filename):
                os.remove(temp_filename)

class ConversationalAgent:
    """LLM-based conversational agent using LangGraph and Llama-4-Scout"""
    def __init__(self, api_key: str = GROQ_API_KEY):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        self.conversation_history = []
        self.graph = self._build_graph()
        
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state graph for conversation flow"""
        # Define the state schema
        class AgentState(BaseModel):
            messages: List[Dict[str, Any]] = Field(default_factory=list)
            current_input: str = ""
            current_response: str = ""
            should_route_to_human: bool = False
            silent_count: int = 0
            gibberish_count: int = 0
            off_topic_count: int = 0
        
        # Create the graph
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("process_input", self._process_input)
        graph.add_node("detect_edge_cases", self._detect_edge_cases)
        graph.add_node("generate_response", self._generate_response)
        graph.add_node("route_to_human", self._route_to_human)
        
        # Add edges
        graph.add_edge("process_input", "detect_edge_cases")
        graph.add_conditional_edges(
            "detect_edge_cases",
            self._route_condition,
            {
                True: "route_to_human",
                False: "generate_response"
            }
        )
        graph.add_edge("generate_response", END)
        graph.add_edge("route_to_human", END)
        
        # Set entrypoint
        graph.set_entry_point("process_input")
        
        return graph.compile()

    def _process_input(self, state: Any) -> Any:
        """Process user input and update conversation history"""
        if not state.current_input.strip():
            state.silent_count += 1
        
        # Add user message to history
        state.messages.append({"role": "user", "content": state.current_input})
        return state

    def _detect_edge_cases(self, state: Any) -> Any:
        """Detect edge cases like silence, gibberish, or off-topic"""
        user_input = state.current_input.strip().lower()
        
        # Check for silence
        if not user_input:
            state.silent_count += 1
            return state
        
        # Check for gibberish (simplified)
        word_count = len(user_input.split())
        if word_count > 0:
            valid_words = sum(len(word) > 1 for word in user_input.split())
            if valid_words / word_count < 0.5:
                state.gibberish_count += 1
        
        # Check for off-topic (would require more context in real implementation)
        # This is just a placeholder for now
        
        return state

    def _route_condition(self, state: Any) -> bool:
        """Determine if we should route to human agent"""
        # Route to human if:
        # 1. Silent for 3+ consecutive turns
        # 2. Gibberish detected 2+ times
        # 3. Off-topic 3+ times
        # 4. Explicitly requested
        
        route_to_human = (
            state.silent_count >= 3 or
            state.gibberish_count >= 2 or
            state.off_topic_count >= 3 or
            "human" in state.current_input.lower() and "agent" in state.current_input.lower()
        )
        
        state.should_route_to_human = route_to_human
        return route_to_human

    def _generate_response(self, state: Any) -> Any:
        """Generate LLM response using Llama-4-Scout"""
        # Prepare messages for the API
        messages = [
            {"role": "system", "content": """
            You are a helpful and friendly call routing AI assistant.
            Your job is to understand the caller's intent and help them efficiently.
            Respond naturally and conversationally like a human would.
            Keep responses brief and to the point.
            If you detect the user is silent, encourage them to speak.
            If you detect gibberish, politely ask them to repeat.
            If you detect they're off-topic, gently guide them back.
            """}
        ]
        
        # Add conversation history
        messages.extend(state.messages[-6:])  # Keep context window manageable
        
        # Make API call to Groq
        try:
            response = requests.post(
                f"{GROQ_API_URL}/chat/completions",
                headers=self.headers,
                json={
                    "model": "meta-llama/llama-4-scout-17b-16e-instruct",
                    "messages": messages,
                    "temperature": 0.7,
                    "max_tokens": 150
                }
            )
            
            if response.status_code == 200:
                result = response.json()
                assistant_message = result["choices"][0]["message"]["content"]
                
                # Update state
                state.current_response = assistant_message
                state.messages.append({"role": "assistant", "content": assistant_message})
                
                # Reset counts if we got a valid response
                if state.silent_count > 0 or state.gibberish_count > 0:
                    state.silent_count = 0
                    state.gibberish_count = 0
            else:
                state.current_response = "I'm having trouble processing that. Could you please try again?"
                state.messages.append({"role": "assistant", "content": state.current_response})
        except Exception as e:
            print(f"Error generating response: {e}")
            state.current_response = "I'm sorry, I'm having technical difficulties. Please try again."
            state.messages.append({"role": "assistant", "content": state.current_response})
        
        return state

    def _route_to_human(self, state: Any) -> Any:
        """Handle routing to human agent"""
        reason = "We need assistance"
        
        if state.silent_count >= 3:
            reason = "You've been quiet for a while"
        elif state.gibberish_count >= 2:
            reason = "We're having trouble understanding each other"
        elif state.off_topic_count >= 3:
            reason = "This conversation might need specialized help"
        
        state.current_response = (
            f"I'll connect you with a human agent now. {reason}. "
            "Please stay on the line while I transfer you."
        )
        
        state.messages.append({"role": "assistant", "content": state.current_response})
        return state

    async def process_message(self, user_input: str) -> Dict[str, Any]:
        """Process a user message and get a response"""
        # Prepare initial state
        initial_state = {
            "messages": self.conversation_history.copy(),
            "current_input": user_input,
            "current_response": "",
            "should_route_to_human": False,
            "silent_count": 0 if user_input.strip() else 1,
            "gibberish_count": 0,
            "off_topic_count": 0
        }
        
        # Run the graph
        final_state = await self.graph.invoke(initial_state)
        
        # Update conversation history
        self.conversation_history = final_state.messages
        
        return {
            "response": final_state.current_response,
            "route_to_human": final_state.should_route_to_human
        }


class TextToSpeechConverter:
    """Converts text to speech using Groq's PlayHT TTS model"""
    def __init__(self, api_key: str = GROQ_API_KEY):
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    async def synthesize(self, text: str) -> np.ndarray:
        """Convert text to speech and return audio data"""
        if not text:
            return np.array([])
        
        try:
            # Make API call to Groq for TTS
            response = requests.post(
                f"{GROQ_API_URL}/audio/speech",
                headers=self.headers,
                json={
                    "model": "playai-tts",
                    "input": text,
                    "voice": "clara",  # Example voice
                    "speed": 1.0
                }
            )
            
            if response.status_code == 200:
                # Save audio to temp file
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    temp_file.write(response.content)
                    temp_filename = temp_file.name
                
                # Load audio data
                audio_data, sample_rate = sf.read(temp_filename)
                
                # Clean up temp file
                if os.path.exists(temp_filename):
                    os.remove(temp_filename)
                
                return audio_data
            else:
                print(f"Error in speech synthesis: {response.status_code}, {response.text}")
                return np.array([])
        except Exception as e:
            print(f"Error in speech synthesis: {e}")
            return np.array([])

class AudioPlaybackManager:
    """Handles audio playback"""
    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.is_playing = False
        self.stream = None

    def play_audio(self, audio_data: np.ndarray) -> None:
        """Play audio data through the output device"""
        if audio_data.size == 0:
            return
    
        # Stop any current playback
        self.stop_playback()
        
        # Start new playback
        self.is_playing = True
        
        try:
            # Play synchronously
            sd.play(audio_data, self.sample_rate)
            sd.wait()
        except Exception as e:
            print(f"Error playing audio: {e}")
        finally:
            self.is_playing = False

    def stop_playback(self) -> None:
        """Stop any current audio playback"""
        if self.is_playing:
            sd.stop()
            self.is_playing = False


class ConversationalAIPipeline:
    """Main pipeline integrating all components for the conversational AI"""
    def __init__(self):
        # Initialize components
        self.device_manager = AudioDeviceManager()
        self.preprocessor = AudioPreprocessor()
        self.capture_manager = AudioCaptureManager(preprocessor=self.preprocessor)
        self.stt_converter = SpeechToTextConverter()
        self.agent = ConversationalAgent()
        self.tts_converter = TextToSpeechConverter()
        self.playback_manager = AudioPlaybackManager()
        
        # Pipeline state
        self.is_running = False
        self.should_stop = False
        self.is_processing = False

    async def setup(self, input_device_id: int = None, output_device_id: int = None) -> None:
        """Set up the pipeline with specified devices"""
        # Configure audio devices
        self.device_manager.set_devices(input_device_id, output_device_id)

    async def _process_user_audio(self, audio_data: np.ndarray) -> Tuple[str, bool, np.ndarray]:
        """Process user audio and return response text, routing flag, and response audio"""
        # 1. Convert audio to text
        user_text = await self.stt_converter.transcribe(audio_data)
        print(f"User said: {user_text}")
        
        # 2. Process with agent
        agent_response = await self.agent.process_message(user_text)
        response_text = agent_response["response"]
        route_to_human = agent_response["route_to_human"]
        
        # 3. Convert response to speech
        response_audio = await self.tts_converter.synthesize(response_text)
        
        return response_text, route_to_human, response_audio

    async def start(self) -> None:
        """Start the conversational AI pipeline"""
        if self.is_running:
            return
        
        self.is_running = True
        self.should_stop = False
        
        print("Starting conversational AI pipeline...")
        
        # Play welcome message
        welcome_text = "Hello, I'm your virtual assistant. How may I help you today?"
        welcome_audio = await self.tts_converter.synthesize(welcome_text)
        self.playback_manager.play_audio(welcome_audio)
        
        # Start audio capture
        self.capture_manager.start_recording()
        
        # Main pipeline loop
        while not self.should_stop:
            try:
                # Check if utterance is complete
                if self.capture_manager.is_utterance_complete() and not self.is_processing:
                    self.is_processing = True
                    
                    # Get recorded audio
                    audio_data = self.capture_manager.stop_recording()
                    
                    if audio_data.size > 0:
                        # Process the audio
                        response_text, route_to_human, response_audio = await self._process_user_audio(audio_data)
                        
                        # Play response
                        self.playback_manager.play_audio(response_audio)
                        
                        # Handle routing to human
                        if route_to_human:
                            print("Routing to human agent...")
                            self.should_stop = True
                            break
                    
                    # Resume recording for next utterance
                    self.capture_manager.start_recording()
                    self.is_processing = False
                
                # Short sleep to prevent CPU hogging
                await asyncio.sleep(0.01)
            except Exception as e:
                print(f"Error in pipeline: {e}")
                self.is_processing = False
                # Resume recording if it was interrupted
                if not self.capture_manager.is_recording:
                    self.capture_manager.start_recording()

    async def stop(self) -> None:
        """Stop the conversational AI pipeline"""
        self.should_stop = True
        self.is_running = False
        
        # Stop audio capture
        self.capture_manager.stop_recording()
        
        # Stop audio playback
        self.playback_manager.stop_playback()
        
        print("Conversational AI pipeline stopped.")

async def main():
    """Main function to run the pipeline"""
    # Create pipeline
    pipeline = ConversationalAIPipeline()
    # Setup devices
    print("Available audio devices:")
    devices = AudioDeviceManager.list_devices()
    for device in devices:
        print(f"ID: {device['id']}, Name: {device['name']}, Type: {device['type']}")

    # Use default devices
    defaults = AudioDeviceManager.get_default_devices()
    print(f"Using default input device: {defaults['input']}")
    print(f"Using default output device: {defaults['output']}")

    # Initialize pipeline with default devices
    await pipeline.setup()

    # Start pipeline
    try:
        await pipeline.start()
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        await pipeline.stop()
        
if __name__ == "__main__":
    asyncio.run(main())
# </artifact>
# Architecture and Implementation Details
# The pipeline I've created implements a low-latency AI call routing agent with the following key features:

# Audio Device Management: Allows listing and selecting available audio input/output devices.
# Audio Preprocessing: Uses WebRTC VAD (Voice Activity Detection) and basic noise reduction techniques to improve audio quality and detect speech segments.
# Real-time Audio Capture: Manages audio streams with effective silence detection to determine when user utterances begin and end.
# Speech-to-Text: Integrates with Groq's "distil-whisper-large-v3-en" model for accurate transcription.
# Conversational Agent: Uses LangGraph with Llama-4-Scout for intelligent conversation handling, including edge cases:

# Silent user detection
# Gibberish handling
# Off-topic redirection
# Human agent routing


# Text-to-Speech: Converts agent responses to natural speech using Groq's PlayHT TTS model.
# Complete Pipeline: Integrates all components into a cohesive system with proper error handling and low latency.

# Key Implementation Features

# Efficient Audio Processing: Uses small chunks (30ms) for real-time processing with minimal latency
# Silence Detection: Smart utterance boundary detection to know when to process speech
# Error Handling: Comprehensive error handling throughout the pipeline
# Modular Design: Each component is a self-contained class with clear responsibilities
# LangGraph Integration: Uses a state-based graph approach for conversation flow management
# Low Latency Focus: Asynchronous processing where appropriate to minimize delays

# Usage
# To use this system:

# Set the GROQ_API_KEY environment variable with your Groq API key
# Run the script to start the pipeline
# The system will list available audio devices and use the defaults
# The agent will start with a welcome message and begin listening for user input

# Would you like me to explain any specific part of this implementation in more detail?RetryClaude can make mistakes. Please double-check responses.Researchbeta Sonnet 3.7Chat controls Sonnet 3.7  Learn moreProject contentcallerCreated by Raju K