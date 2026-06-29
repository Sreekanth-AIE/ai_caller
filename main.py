from ai_caller_agent import agent, greet_user, process_input, route_call, escalate_call, DEPARTMENT_MAP
from TTS import TTSConfig, GroqTTSModel, VoiceType, AudioFormat, GroqTTSProcessor
from STT import STTConfig, GroqSTTProcessor, WhisperModel   
import soundfile as sf
import sounddevice as sd
import io
import numpy as np
import time

# Initialize the TTS configuration=================================================================
tts_config = TTSConfig(model=GroqTTSModel.PLAYAI_TTS, voice=VoiceType.CHEYENNE, response_format=AudioFormat.MP3)
tts_processor = GroqTTSProcessor(config=tts_config)

# Initialize the STT configuration=================================================================
stt_config = STTConfig(model=WhisperModel.DISTIL_LARGE_V3, response_format="text")
stt_processor = GroqSTTProcessor(stt_config)
    
# Initialize the input device selection========================================================
print("\nAvailable Audio Input Devices:")
devices = sd.query_devices()
input_devices = []

for idx, device in enumerate(devices):
    if device['max_input_channels'] > 0:
        input_devices.append(idx)
        print(f"  [{idx}]: {device['name']}")
    
# Device selection
try:
    device_id = int(input("Select input device: "))
    if device_id not in input_devices:
        device_id = input_devices[0]
        print(f"Invalid selection, using device {device_id}")
except (ValueError, KeyboardInterrupt):
    device_id = input_devices[27]
    print(f"Using default device {device_id}")
    
sample_rate = 16000
duration = 10
            
def record_audio(duration=duration, sample_rate=sample_rate, device_id=device_id):
    try:
        print("Recording in 3... 2... 1...")
        recording = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype=np.float32,
            device=device_id
        )
        
        for j in range(duration, 0, -1):
            print(f"Recording... {j} seconds remaining", end="\r")
            time.sleep(1)
        
        print("\n✅ Recording complete!")
        sd.wait()
        
        # Test transcription
        print("🔄 Processing with Groq STT...")
        result = stt_processor.transcribe_audio(recording[:, 0], sample_rate).text
    
    except Exception as e:
        print(f"Error during recording: {e}")
        result = "problem with recording user input not transcribed"
    
    return result

def play_audio(text):
    """Play audio data using sounddevice."""
    try:
        audio_data = tts_processor.generate_speech(text)
        audio_bytes = io.BytesIO(audio_data.audio_data)
        audio, samplerate = sf.read(audio_bytes)  # Read the audio data to ensure it's valid
        sd.play(audio, samplerate=samplerate)
        sd.wait()  # Wait until the sound has finished playing
    except Exception as e:
        print(f"Error playing audio: {e}")
        print(f"showing the input text instead: {text}")

# Initialize the state
initial_state = {
    "history": [],
    "turns": 0,
    "detected_intent": None,
    "escalation": False
}
    

# Start with greeting
print("Starting conversation...")
state = greet_user(initial_state)
play_audio(state['history'][-1])
print(f"Agent: {state['history'][-1]}")

# Continue conversation until we reach an end state
while True:
    # Get user input
    # user_input = input("You: ")
    user_input = record_audio()
    
    # Update state with user input
    state["history"].append(user_input)
    
    # Debug info
    print("Debug - Current state before processing:")
    print(f"  Turns: {state.get('turns', 0)}")
    print(f"  History length: {len(state['history'])}")
    
    # Process the input through the process_input node
    result = process_input(state)
        
    # Update state with the response
    state["history"].append(result["history"][0])
    state["turns"] = state.get("turns", 0) + 1
    state["detected_intent"] = result.get("detected_intent")
    state["escalation"] = result.get("escalation", False)
    
    # Print the agent's response
    print(f"Agent: {state['history'][-1]}")
    play_audio(state['history'][-1])
    
    # Debug info after processing
    print(f"Debug - Updated state:")
    print(f"  Turns: {state.get('turns', 0)}")
    print(f"  Intent: {state.get('detected_intent')}")
    print(f"  Escalation: {state.get('escalation')}")
    
    # Check if we've reached an end state
    if state.get("detected_intent") or state.get("escalation") or state.get("turns", 0) >= 4:
        print("Ending conversation.")
        print(f"Detected intent: {state.get('detected_intent')}")
        print(f"Escalation: {state.get('escalation')}")
        print(f"Turns: {state.get('turns', 0)}")
        break

# Final message based on outcome
if state.get("detected_intent"):
    dept = DEPARTMENT_MAP[state["detected_intent"]]
    print(f"Call routed to: {dept}")
    # Simulate routing
    route_result = route_call(state)
    print(f"Agent: {route_result['history'][0]}")
else:
    print("Call escalated to human agent.")
    # Simulate escalation
    escalate_result = escalate_call(state)
    print(f"Agent: {escalate_result['history'][0]}")