from ai_caller_agent import agent, greet_user, process_input, route_call, escalate_call, DEPARTMENT_MAP
from TTS import TTSConfig, GroqTTSModel, VoiceType, AudioFormat, GroqTTSProcessor
from STT import STTConfig, GroqSTTProcessor, WhisperModel   
import io
import numpy as np
import time

# Initialize the TTS configuration=================================================================
tts_config = TTSConfig(model=GroqTTSModel.PLAYAI_TTS, voice=VoiceType.CHEYENNE, response_format=AudioFormat.MP3)
tts_processor = GroqTTSProcessor(config=tts_config)

# Initialize the STT configuration=================================================================
stt_config = STTConfig(model=WhisperModel.DISTIL_LARGE_V3, response_format="text")
stt_processor = GroqSTTProcessor(stt_config)
    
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
print(f"Agent: {state['history'][-1]}")

# Continue conversation until we reach an end state
while True:
    # Get user input
    # user_input = input("You: ")
    user_input = stt_processor.transcribe_audio().text
    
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