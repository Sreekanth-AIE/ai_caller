import os
import uuid
from dotenv import load_dotenv
from typing import TypedDict, List, Optional
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# --- 1. Define the State for our Graph ---
class AgentState(TypedDict):
    conversation_history: List[BaseMessage]
    user_input: str
    agent_response: Optional[str]
    intent: str
    retries: int

# --- 2. Setup the LLM and Configuration ---
load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY environment variable not set!")

MAX_RETRIES = 2
LLM_MODEL = "llama3-70b-8192"
intent_llm = ChatGroq(
    model=LLM_MODEL,
    temperature=0,
    model_kwargs={"response_format": {"type": "json_object"}},
)

# --- 3. Define the Nodes of the Graph (as Python functions) ---

def greet_user(state: AgentState):
    print("Executing node: greet_user")
    initial_message = (
        "Hello! Welcome to our AI Assistant. I can help route you to one of "
        "our four service departments: Sales, Marketing, Development, or Operations. "
        "How can I help you today?"
    )
    state['agent_response'] = initial_message
    state['conversation_history'] = [AIMessage(content=initial_message)]
    state['retries'] = 0
    return state

def classify_intent(state: AgentState):
    print(f"Executing node: classify_intent (Retries: {state.get('retries', 0)})")
    user_input = state['user_input']
    history = state.get('conversation_history', [])
    history.append(HumanMessage(content=user_input))
    state['conversation_history'] = history

    prompt = f"""
    You are an expert intent classification system. Analyze the user's message based on the conversation history
    and classify the intent into ONE of the following categories:
    - "Sales": Inquiries about purchasing, pricing, or products.
    - "Marketing": Inquiries about advertising, partnerships, or public relations.
    - "Development": Technical questions, API support, or software engineering topics.
    - "Operations": Inquiries about billing, account status, or internal business processes.
    - "Ambiguous": If the intent is unclear, off-topic, or a general greeting.

    Conversation History:
    {history}

    Latest User Message: "{user_input}"

    Provide your response in a JSON object with a single key "intent". Example: {{"intent": "Sales"}}
    """
    response = intent_llm.invoke(prompt)
    try:
        # Using .json() is more robust for groq's json mode
        intent = response.json().get("intent", "Ambiguous")
    except Exception:
        intent = "Ambiguous"
        
    print(f"LLM classified intent as: {intent}")
    state['intent'] = intent
    return state

def generate_response_and_history(state: AgentState, message: str):
    state['agent_response'] = message
    state['conversation_history'].append(AIMessage(content=message))
    return state

def handle_sales(state: AgentState):
    print("Executing node: handle_sales")
    return generate_response_and_history(state, "Understood. Routing you to the Sales department now. An agent will be with you shortly.")

def handle_marketing(state: AgentState):
    print("Executing node: handle_marketing")
    return generate_response_and_history(state, "Got it. Connecting you to our Marketing team. Please hold.")

def handle_dev(state: AgentState):
    print("Executing node: handle_dev")
    return generate_response_and_history(state, "Okay. Transferring you to the Development support team.")

def handle_operations(state: AgentState):
    print("Executing node: handle_operations")
    return generate_response_and_history(state, "Perfect. I'll connect you with someone from our Operations department.")

def handle_ambiguous(state: AgentState):
    print("Executing node: handle_ambiguous")
    state['retries'] += 1
    response_message = (
        "I'm sorry, I didn't quite catch that. Could you please describe what you need help with again? "
        "You can ask for Sales, Marketing, Development, or Operations."
    )
    return generate_response_and_history(state, response_message)

def escalate_to_human(state: AgentState):
    print("Executing node: escalate_to_human")
    response_message = (
        "I seem to be having trouble understanding your request. To make sure you get the best help, "
        "I am transferring you to a human staff member now. Please wait a moment."
    )
    state['intent'] = 'Escalate'
    return generate_response_and_history(state, response_message)

# --- 4. Define the Conditional Edges for Routing ---
def decide_next_node(state: AgentState):
    print("Executing edge: decide_next_node")
    intent = state['intent']
    if intent == "Ambiguous":
        if state['retries'] >= MAX_RETRIES:
            print("Decision: Max retries reached. Escalating.")
            return "escalate_to_human"
        else:
            print("Decision: Intent is ambiguous. Asking user to clarify.")
            return "handle_ambiguous"
    
    routing_map = {"Sales": "handle_sales", "Marketing": "handle_marketing", "Development": "handle_dev", "Operations": "handle_operations"}
    return routing_map.get(intent, "handle_ambiguous")

# --- 5. Assemble and Compile the Graph ---
workflow = StateGraph(AgentState)

workflow.add_node("greet_user", greet_user)
workflow.add_node("classify_intent", classify_intent)
workflow.add_node("handle_sales", handle_sales)
workflow.add_node("handle_marketing", handle_marketing)
workflow.add_node("handle_dev", handle_dev)
workflow.add_node("handle_operations", handle_operations)
workflow.add_node("handle_ambiguous", handle_ambiguous)
workflow.add_node("escalate_to_human", escalate_to_human)

workflow.set_conditional_entry_point(
    lambda state: "classify_intent" if state.get("conversation_history") else "greet_user"
)

workflow.add_edge("greet_user", END)

workflow.add_conditional_edges(
    "classify_intent",
    decide_next_node,
    {
        "handle_sales": END, "handle_marketing": END, "handle_dev": END, 
        "handle_operations": END, "escalate_to_human": END,
        "handle_ambiguous": END
    }
)

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# --- 6. Simplified and Corrected Testing Code Block ---

if __name__ == "__main__":
    print("AI Call Assistant Agent Initialized. Type 'quit' to exit.")

    while True: # Outer loop for starting new conversations
        convo_id = str(uuid.uuid4())
        config = {"configurable": {"thread_id": convo_id}}
        
        # Start the conversation with an empty dictionary to trigger the entry point
        initial_response = app.invoke({}, config)
        print(f"\nAI Assistant: {initial_response.get('agent_response', 'Error: No response generated.')}")

        # Inner loop for the active conversation
        while True:
            user_text = input("You: ")
            if user_text.lower() in ["quit", "exit"]:
                break # Exit the inner loop to quit the program
            
            try:
                # Continue the conversation with the new user input
                response = app.invoke({"user_input": user_text}, config)
                agent_output = response.get('agent_response', "An error occurred.")
                print(f"\nAI Assistant: {agent_output}")

                # Check if the graph has reached an END state
                current_state = app.get_state(config)
                if not current_state.next:
                    print("\n--- Conversation Ended. Ready for a new call. ---\n")
                    break # Exit inner loop to start a new conversation

            except Exception as e:
                print(f"An error occurred during invoke: {e}")
                break
        
        # If the user typed 'quit', exit the outer loop and end the program
        if user_text.lower() in ["quit", "exit"]:
            print("Exiting program.")
            break