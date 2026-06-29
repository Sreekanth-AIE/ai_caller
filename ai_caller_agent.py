from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from groq import Groq
import os
import json
import dotenv

dotenv.load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.environ.get("GROQ"))

# Define state structure
class AgentState(TypedDict):
    history: Annotated[list, lambda a, b: a + b]  # Conversation history
    turns: Annotated[int, lambda a, b: b + 1]  # Track conversation turns
    detected_intent: str | None  # Detected department code
    escalation: bool  # Flag for human handover

# Department mapping (replace with actual codes)
DEPARTMENT_MAP = {
    "1": "onboarding",
    "2": "Technical Support",
    "3": "Sales",
    "4": "Account Management"
}

# System prompt for intent detection
SYSTEM_PROMPT = f"""You are a customer service routing assistant. Your task is to:
1. Engage in natural conversation to determine which department the customer needs
2. Map the problem to one of these departments ONLY: {json.dumps(DEPARTMENT_MAP)}
3. Respond ONLY with JSON format: {{"intent": "department_code", "response": "text"}}

Guidelines:
- Keep responses concise and conversational
- If a customer's request does not clearly match one of our departments, ask clarifying questions
- DO NOT invent or hallucinate departments or services that aren't in our list
- Only route to departments listed in our department map (1: Billing, 2: Technical Support, 3: Sales, 4: Account Management)
- If unable to determine after 3 exchanges, escalate to human by returning intent: null
- For the "intent" field, return ONLY the numeric code (1, 2, 3, or 4), not the department name
- Example: {{"intent": "2", "response": "I'll connect you with technical support for your internet issues."}}
- Handle ambiguous requests by asking helpful questions that reference our available departments
- Never make up information about what services we offer - stick strictly to routing to our 4 departments"""

def route_prompt(state: AgentState):
    """Send prompt to LLM and get routing decision"""
    history = state["history"]
    
    # Print history for debugging
    print(f"Current history: {history}")
    
    # Prepare conversation for the LLM
    conv = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Add history messages, skipping the first element if it's a greeting
    for i, msg in enumerate(history):
        # Skip system message at beginning
        role = "user" if i % 2 != 0 else "assistant"
        conv.append({"role": role, "content": msg})
    
    try:
        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=conv,
            response_format={"type": "json_object"},
            temperature=0.2
        )
        
        response_text = response.choices[0].message.content
        print(f"Raw LLM response: {response_text}")
        
        try:
            result = json.loads(response_text)
            return result
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON from LLM: {e}")
            print(f"Response was: {response_text}")
            return {"intent": None, "response": "I need to transfer you to an agent for assistance."}
    except Exception as e:
        print(f"Error calling LLM API: {e}")
        return {"intent": None, "response": "Let me transfer you to an agent."}

# Define nodes
def greet_user(state: AgentState):
    """Greet the user with a welcome message"""
    print("Greeting user...")
    # Don't use LLM for the greeting, just return a fixed message
    greeting = "Welcome to Company Support. We can help with Billing, Technical Support, Sales, or Account Management. How can I assist you today?"
    return {
        "history": [greeting],
        "turns": 0,  # Reset turn counter to ensure it starts at 0
        "detected_intent": None,
        "escalation": False
    }

def process_input(state: AgentState):
    """Process user input and generate appropriate response"""
    # Max turns limit to prevent infinite loops
    if state["turns"] >= 4:  # After 4 turns, escalate regardless
        print("Max turns reached. Escalating to human.")
        return {
            "history": ["I'll connect you with a human agent who can help you further."],
            "escalation": True
        }
    
    # Reminder about available departments after first unclear turn
    if state["turns"] == 1 and not state.get("detected_intent"):
        # Add a reminder to the history about available departments
        state["history"].append("Remember, I can route you to Billing, Technical Support, Sales, or Account Management.")
    
    # Call LLM to get response
    result = route_prompt(state)
    print(f"LLM Result: {result}")
    
    # Make sure intent is always a string or None, never a department name
    detected_intent = result.get("intent")
    
    # Verify intent is valid
    if detected_intent and detected_intent not in DEPARTMENT_MAP:
        print(f"Invalid intent returned: {detected_intent}, ignoring")
        detected_intent = None
        
        # Override response to remind about available departments
        result["response"] = "I can connect you with Billing, Technical Support, Sales, or Account Management. Could you please clarify which department would best handle your request?"
    
    # Return the updated state
    return {
        "history": [result["response"]],
        "detected_intent": detected_intent,
        "escalation": state["turns"] >= 3 and not detected_intent
    }

def route_call(state: AgentState):
    """Route call to appropriate department based on detected intent"""
    intent = state.get("detected_intent")
    
    # Check if intent is valid and exists in our department map
    if not intent or intent not in DEPARTMENT_MAP:
        print(f"Warning: Unknown department code '{intent}'. Escalating to human.")
        return {
            "history": ["I need to transfer you to a human agent to better assist you."],
            "escalation": True
        }
    
    # Intent is valid, proceed with routing
    # Integration point with Asterisk
    print(f"Routing to department: {DEPARTMENT_MAP[intent]}")
    return {"history": [f"Connecting you to our {DEPARTMENT_MAP[intent]} department..."]}

def escalate_call(state: AgentState):
    print("Escalating to human agent")
    return {"history": ["Let me connect you with a human agent"]}

# Build graph
builder = StateGraph(AgentState)

# Add nodes
builder.add_node("greet", greet_user)
builder.add_node("process", process_input)
builder.add_node("route", route_call)
builder.add_node("escalate", escalate_call)

# Set initial state
builder.set_entry_point("greet")

# Define transitions
builder.add_edge("greet", "process")

def decide_next(state: AgentState):
    if state.get("escalation"):
        return "escalate"
    elif state.get("detected_intent"):
        return "route"
    else:
        return "process"

builder.add_conditional_edges(
    "process",
    decide_next,
    {
        "process": "process",
        "route": "route",
        "escalate": "escalate"
    }
)

builder.add_edge("route", END)
builder.add_edge("escalate", END)

# Compile the graph
agent = builder.compile()

# Example usage is commented out to avoid running automatically on import
"""
initial_state = {
    "history": [],
    "turns": 0,
    "detected_intent": None,
    "escalation": False
}

# Simulate conversation flow
response = agent.invoke(initial_state)
"""

# For production use:
# 1. Integrate STT/TTS hooks
# 2. Add telephony system integration
# 3. Implement conversation timeout
# 4. Add error handling

if __name__ == "__main__":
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
        user_input = input("You: ")
        
        # Update state with user input
        state["history"].append(user_input)
        
        # Debug info
        print(f"Debug - Current state before processing:")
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