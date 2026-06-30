import os
from typing import TypedDict, List, Optional, Literal, Annotated
from pydantic import BaseModel, Field
import operator

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from email_utils import fetch_unread_emails, send_reply

# Initialize the LLM (using the Groq model matching the repository patterns)
# Falls back to llama-3.1-8b-instant if not configured otherwise
LLM_MODEL = "llama-3.1-8b-instant"
llm = ChatGroq(model=LLM_MODEL, api_key=os.getenv("GROQ_API_KEY"))

# -----------------------------
# 1) State & Schemas
# -----------------------------

class EmailMessage(TypedDict):
    id: str
    message_id: str
    subject: str
    sender: str
    date: str
    body: str
    summary: Optional[str]
    word_count: int

class EmailActionIntent(BaseModel):
    action: Literal["check", "reply", "other"] = Field(
        ..., 
        description="The action the user wants to perform. 'check' for checking emails, 'reply' for responding to an email, or 'other'."
    )
    target_email_id: Optional[str] = Field(
        None, 
        description="If action is 'reply', the ID of the email to reply to (e.g. '1', '2' or full message ID)."
    )
    target_sender: Optional[str] = Field(
        None,
        description="If action is 'reply', the name/email of the sender they want to reply to (if no specific ID given)."
    )
    reply_instruction: Optional[str] = Field(
        None, 
        description="The message content or instruction for the reply (e.g., 'tell them I am busy')."
    )

class EmailAgentState(TypedDict):
    # User Input
    user_query: str
    
    # Parsed Intent
    action: str  # "check", "reply", "other"
    target_email_id: Optional[str]
    target_sender: Optional[str]
    reply_instruction: Optional[str]
    
    # Processed Data
    emails: List[EmailMessage]
    reply_draft: Optional[str]
    
    # Agent Output
    response: str

# -----------------------------
# 2) Graph Nodes
# -----------------------------

def parse_intent_node(state: EmailAgentState) -> dict:
    """
    Parses the user query using structured LLM output to decide what the user wants to do.
    """
    structured_llm = llm.with_structured_output(EmailActionIntent)
    
    system_prompt = (
        "You are an AI Email Assistant. Your job is to classify the user's intent. "
        "The user can ask to check for new/unread emails or ask to reply to an email. "
        "Extract details accordingly."
    )
    
    try:
        parsed = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=state["user_query"])
        ])
        
        return {
            "action": parsed.action,
            "target_email_id": parsed.target_email_id,
            "target_sender": parsed.target_sender,
            "reply_instruction": parsed.reply_instruction,
        }
    except Exception as e:
        # Fallback in case of API issues
        return {
            "action": "other",
            "response": f"Error parsing your request: {str(e)}"
        }

def fetch_emails_node(state: EmailAgentState) -> dict:
    """
    Fetches the unread emails from the inbox and records word counts.
    """
    if state.get("action") != "check":
        return {}
    
    try:
        emails_list = fetch_unread_emails(limit=5)
        processed_emails = []
        for em in emails_list:
            word_count = len(em["body"].split())
            processed_emails.append({
                "id": em["id"],
                "message_id": em["message_id"],
                "subject": em["subject"],
                "sender": em["sender"],
                "date": em["date"],
                "body": em["body"],
                "word_count": word_count,
                "summary": None
            })
        return {"emails": processed_emails}
    except Exception as e:
        return {"response": f"Failed to fetch emails: {str(e)}"}

def summarize_emails_node(state: EmailAgentState) -> dict:
    """
    Summarizes emails if they exceed 250 words.
    """
    emails = state.get("emails", [])
    if not emails:
        return {}
    
    updated_emails = []
    for em in emails:
        # Check if summarization is needed (word count > 250)
        if em["word_count"] > 250:
            summary_prompt = (
                f"Please write a concise bullet-point summary of the following email. "
                f"Highlight key information and any action items.\n\n"
                f"From: {em['sender']}\n"
                f"Subject: {em['subject']}\n"
                f"Body:\n{em['body']}"
            )
            try:
                summary_response = llm.invoke([HumanMessage(content=summary_prompt)])
                em["summary"] = summary_response.content.strip()
            except Exception as e:
                em["summary"] = f"(Failed to generate summary: {str(e)})"
        updated_emails.append(em)
        
    return {"emails": updated_emails}

def draft_reply_node(state: EmailAgentState) -> dict:
    """
    Drafts a reply to a selected email based on the user's instructions.
    """
    if state.get("action") != "reply":
        return {}
        
    # We need to find the email the user is referencing
    target_id = state.get("target_email_id")
    target_sender = state.get("target_sender")
    reply_inst = state.get("reply_instruction")
    
    if not reply_inst:
        return {"response": "I understand you want to reply, but I couldn't extract your reply instructions. Please tell me what to say."}
        
    # If we don't have emails in the state, fetch them first to find the match
    emails = state.get("emails", [])
    if not emails:
        try:
            # Fetch unread emails to find a match
            emails = fetch_unread_emails(limit=10)
        except Exception as e:
            return {"response": f"Could not access your inbox to find the email: {str(e)}"}
            
    # Find matching email
    selected_email = None
    if target_id:
        for em in emails:
            if str(em.get("id")) == str(target_id) or target_id in em.get("message_id", ""):
                selected_email = em
                break
    elif target_sender:
        for em in emails:
            if target_sender.lower() in em.get("sender", "").lower():
                selected_email = em
                break
                
    # Fallback to the latest email if no match found but unread emails exist
    if not selected_email and emails:
        selected_email = emails[0]
        
    if not selected_email:
        return {"response": "I couldn't find any matching unread email in your inbox to reply to."}
        
    # Generate draft using LLM
    draft_prompt = (
        f"You are writing an email reply draft. Respond to the email below based on the user's instructions.\n\n"
        f"User Instruction: \"{reply_inst}\"\n\n"
        f"Original Email:\n"
        f"From: {selected_email['sender']}\n"
        f"Subject: {selected_email['subject']}\n"
        f"Body:\n{selected_email['body']}\n\n"
        f"Write a professional, context-appropriate reply. Do not include subject headers in your response, just the body of the reply email."
    )
    
    try:
        draft_response = llm.invoke([HumanMessage(content=draft_prompt)])
        draft_text = draft_response.content.strip()
        
        # Save selected email back into state for next steps
        return {
            "emails": [selected_email], 
            "reply_draft": draft_text
        }
    except Exception as e:
        return {"response": f"Failed to draft a reply: {str(e)}"}

def format_output_node(state: EmailAgentState) -> dict:
    """
    Formats the final response based on the action taken.
    """
    action = state.get("action")
    emails = state.get("emails", [])
    reply_draft = state.get("reply_draft")
    
    if action == "check":
        if not emails:
            return {"response": "🎉 You have no unread emails!"}
            
        output = [f"Found {len(emails)} unread email(s):\n"]
        for idx, em in enumerate(emails, 1):
            output.append(f"### Email {idx} (ID: {em['id']})")
            output.append(f"**From:** {em['sender']}")
            output.append(f"**Subject:** {em['subject']}")
            output.append(f"**Date:** {em['date']}")
            output.append(f"**Word Count:** {em['word_count']}")
            
            if em["summary"]:
                output.append("\n**Summary (Auto-generated since word count > 250):**")
                output.append(em["summary"])
                output.append("\n**Original Full Body:**")
            
            output.append(f"```\n{em['body']}\n```")
            output.append("-" * 40)
            
        return {"response": "\n".join(output)}
        
    elif action == "reply":
        if not reply_draft or not emails:
            return {} # Keep existing response
            
        selected = emails[0]
        output = [
            "### Crafted Reply Draft",
            f"**To:** {selected['sender']}",
            f"**Subject:** Re: {selected['subject']}",
            "\n**Draft Content:**",
            f"```\n{reply_draft}\n```\n",
            "**Note:** To send this draft, run the send function or reply with 'approve send'."
        ]
        return {"response": "\n".join(output)}
        
    elif action == "other":
        # Keep response or format generic
        resp = state.get("response", "I can help you check unread emails or draft replies. Try asking 'check for mails'!")
        return {"response": resp}
        
    return {}

# -----------------------------
# 3) Workflow Router Decision
# -----------------------------

def route_action(state: EmailAgentState) -> Literal["fetch_emails", "draft_reply", "format_output"]:
    action = state.get("action")
    if action == "check":
        return "fetch_emails"
    elif action == "reply":
        return "draft_reply"
    else:
        return "format_output"

# -----------------------------
# 4) Compile the Graph
# -----------------------------

graph = StateGraph(EmailAgentState)

# Add nodes
graph.add_node("parse_intent", parse_intent_node)
graph.add_node("fetch_emails", fetch_emails_node)
graph.add_node("summarize_emails", summarize_emails_node)
graph.add_node("draft_reply", draft_reply_node)
graph.add_node("format_output", format_output_node)

# Build connections
graph.add_edge(START, "parse_intent")
graph.add_conditional_edges(
    "parse_intent",
    route_action,
    {
        "fetch_emails": "fetch_emails",
        "draft_reply": "draft_reply",
        "format_output": "format_output"
    }
)
graph.add_edge("fetch_emails", "summarize_emails")
graph.add_edge("summarize_emails", "format_output")
graph.add_edge("draft_reply", "format_output")
graph.add_edge("format_output", END)

email_agent = graph.compile()
