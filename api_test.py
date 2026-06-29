from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel
from typing import Optional
import base64
import io

# Import your existing components
from ai_caller_agent import process_input, DEPARTMENT_MAP
from STT import STTConfig, GroqSTTProcessor, WhisperModel

app = FastAPI(title="AI Agent Service", version="1.0.0")

# Initialize the STT configuration
stt_config = STTConfig(model=WhisperModel.DISTIL_LARGE_V3, response_format="text")
stt_processor = GroqSTTProcessor(stt_config)

# Request model
class AudioRequest(BaseModel):
    audio_data: str  # base64 encoded audio

# Response model
class AgentResponse(BaseModel):

    text: str
    intent: Optional[str] = None

@app.post("/process-audio", response_model=AgentResponse)
async def process_audio(request: AudioRequest):
    """
    Process audio input and return agent response with intent.
    
    Args:
        request: AudioRequest containing base64 encoded audio
        
    Returns:
        AgentResponse with agent text and detected intent
    """
    try:
        # Decode base64 audio to bytes
        try:
            audio_bytes = base64.b64decode(request.audio_data)
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid base64 audio data: {str(e)}"
            )
        
        # Convert audio bytes to text using STT processor
        try:
            transcription_result = stt_processor.transcribe_audio(audio_bytes)
            user_input = transcription_result.text
            
            if not user_input or user_input.strip() == "":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Could not transcribe audio or audio is empty"
                )
                
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Speech-to-text processing failed: {str(e)}"
            )
        
        # Create simple state for agent processing
        second_state = {
            "history": ["Welcome to Green Ads Global Support. We can help with Billing, Technical Support, Sales, or Account Management. How can I assist you today?",user_input],
            "turns": 1,
            "detected_intent": None,
            "escalation": False
        }
        
        # Process through the agent
        try:
            result = process_input(second_state)
            
            # Extract agent response and intent
            agent_text = result["history"][-1] if result["history"][-1] else "I'm sorry, I couldn't process your request."
            detected_intent = result.get("detected_intent")
            
            return AgentResponse(
                text=agent_text,
                intent=DEPARTMENT_MAP[detected_intent]
            )
            
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Agent processing failed: {str(e)}"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {str(e)}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)