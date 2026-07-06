import logging
import operator
import os
import re
from typing import Annotated, List, Literal, Optional, TypedDict

from dotenv import load_dotenv, find_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

# Updated import to use the new package structure
from app.utils import fetch_unread_emails, send_reply, delete_email_by_id

# Initialize logger for the backend
logger = logging.getLogger("email_agent.backend")

# Load environment variables robustly using find_dotenv() before initializing LLM
dotenv_path = find_dotenv()
if dotenv_path:
    logger.info(f"Loading env from {dotenv_path}")
    load_dotenv(dotenv_path)
else:
    logger.warning("No .env file found by find_dotenv()")

# Initialize the LLM
LLM_MODEL = "llama-3.1-8b-instant"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    logger.error("GROQ_API_KEY is missing from environment. LLM initialization will fail.")
else:
    logger.info("Initializing ChatGroq LLM...")

llm = ChatGroq(model=LLM_MODEL, api_key=GROQ_API_KEY)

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
    action: Literal["check", "reply", "send", "delete", "other"] = Field(
        ..., 
        description="The action the user wants to perform. 'check' for checking emails, 'reply' for responding/drafting, 'send' for sending the draft, 'delete' for deleting an email, or 'other' for general chat."
    )
    target_email_id: Optional[str] = Field(
        None, 
        description="If action is 'reply' or 'delete', the ID or index of the email (e.g. '1', '2', 'first', 'last' or full message ID)."
    )
    target_sender: Optional[str] = Field(
        None,
        description="If action is 'reply' or 'delete', the name/email of the sender they want to target (if no specific ID given)."
    )
    reply_instruction: Optional[str] = Field(
        None, 
        description="The message content or instruction for the reply (e.g., 'tell them I am busy')."
    )

class EmailAgentState(TypedDict):
    user_query: str
    action: str  # "check", "reply", "send", "delete", "other"
    target_email_id: Optional[str]
    target_sender: Optional[str]
    reply_instruction: Optional[str]
    emails: List[EmailMessage]
    reply_draft: Optional[str]
    response: str
    email_user: Optional[str]
    email_pass: Optional[str]

# -----------------------------
# Helper function for matching email
# -----------------------------
def resolve_target_email(target_id: Optional[str], target_sender: Optional[str], emails: List[EmailMessage]) -> Optional[EmailMessage]:
    """
    Tries to find a matching email from the list by sender, numerical index, or exact ID.
    """
    if not emails:
        return None

    # 1. Try to find by sender name/email
    if target_sender:
        logger.info(f"Resolving target email by sender: {target_sender}")
        for em in emails:
            if target_sender.lower() in em.get("sender", "").lower():
                return em

    if not target_id:
        return None

    target_id_str = str(target_id).strip().lower()

    # 2. Try to find by numerical/positional index
    index_map = {
        "first": 0, "1st": 0, "one": 0, "1": 0,
        "second": 1, "2nd": 1, "two": 1, "2": 1,
        "third": 2, "3rd": 2, "three": 2, "3": 2,
        "fourth": 3, "4th": 3, "four": 3, "4": 3,
        "fifth": 4, "5th": 4, "five": 4, "5": 4,
        "last": -1
    }
    
    if target_id_str in index_map:
        idx = index_map[target_id_str]
        if idx == -1:
            return emails[-1]
        elif 0 <= idx < len(emails):
            return emails[idx]

    # 3. If target_id is digit (e.g. index 6 or actual sequence ID)
    if target_id_str.isdigit():
        val = int(target_id_str)
        # Check if it could be a 1-based index in the emails list
        if 1 <= val <= len(emails):
            return emails[val - 1]
            
    # 4. Try to match the exact ID or message_id
    for em in emails:
        if str(em.get("id")) == target_id_str or target_id_str in em.get("message_id", "").lower():
            return em
            
    return None

# -----------------------------
# 2) Graph Nodes
# -----------------------------

def parse_intent_node(state: EmailAgentState) -> dict:
    """
    Parses the user query using structured LLM output to decide what the user wants to do.
    """
    logger.info(f"NODE: parse_intent_node - Parsing user query: '{state['user_query']}'")
    structured_llm = llm.with_structured_output(EmailActionIntent)
    
    system_prompt = (
        "You are an AI Email Assistant. Your job is to classify the user's intent.\n"
        "Possible actions:\n"
        "- 'check': The user wants to check/fetch unread/new emails.\n"
        "- 'reply': The user wants to write/draft/respond to an email (needs reply_instruction).\n"
        "- 'send': The user wants to send, approve, confirm, or dispatch a drafted reply.\n"
        "- 'delete': The user wants to delete, trash, or discard a specific email.\n"
        "- 'other': General conversation, greeting, or helper queries.\n"
        "Extract details accordingly."
    )
    
    try:
        parsed = structured_llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=state["user_query"])
        ])
        
        logger.info(f"Successfully parsed intent. Action: {parsed.action}, Target Email ID: {parsed.target_email_id}, Target Sender: {parsed.target_sender}, Instruction length: {len(parsed.reply_instruction) if parsed.reply_instruction else 0}")
        
        return {
            "action": parsed.action,
            "target_email_id": parsed.target_email_id,
            "target_sender": parsed.target_sender,
            "reply_instruction": parsed.reply_instruction,
        }
    except Exception as e:
        logger.error(f"Error parsing intent: {e}", exc_info=True)
        return {
            "action": "other",
            "response": f"Failed to parse query intent. Error details: {str(e)}"
        }

def fetch_emails_node(state: EmailAgentState) -> dict:
    """
    Fetches the unread emails from the inbox and records word counts.
    """
    logger.info("NODE: fetch_emails_node - Triggered.")
    if state.get("action") != "check":
        logger.info("Skipping fetch_emails_node since action is not 'check'.")
        return {}
    
    try:
        email_user = state.get("email_user")
        email_pass = state.get("email_pass")
        emails_list = fetch_unread_emails(email_user=email_user, email_pass=email_pass, limit=5)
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
        logger.info(f"Fetched and processed {len(processed_emails)} unread email(s).")
        return {"emails": processed_emails}
    except Exception as e:
        logger.error(f"Error in fetch_emails_node: {e}", exc_info=True)
        return {"response": f"Failed to fetch emails: {str(e)}"}

def summarize_emails_node(state: EmailAgentState) -> dict:
    """
    Summarizes emails if they exceed 250 words.
    """
    logger.info("NODE: summarize_emails_node - Triggered.")
    emails = state.get("emails", [])
    if not emails:
        logger.info("No emails to summarize.")
        return {}
    
    updated_emails = []
    for em in emails:
        # Check if summarization is needed (word count > 250)
        if em["word_count"] > 250:
            logger.info(f"Email ID {em['id']} is long ({em['word_count']} words). Triggering LLM summarization...")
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
                logger.info(f"Successfully generated summary for email ID {em['id']}.")
            except Exception as e:
                logger.error(f"Error generating summary for email ID {em['id']}: {e}", exc_info=True)
                em["summary"] = f"(Failed to generate summary: {str(e)})"
        else:
            logger.info(f"Email ID {em['id']} is short ({em['word_count']} words). No summarization needed.")
        updated_emails.append(em)
        
    return {"emails": updated_emails}

def draft_reply_node(state: EmailAgentState) -> dict:
    """
    Drafts a reply to a selected email based on the user's instructions.
    """
    logger.info("NODE: draft_reply_node - Triggered.")
    if state.get("action") != "reply":
        logger.info("Skipping draft_reply_node since action is not 'reply'.")
        return {}
        
    target_id = state.get("target_email_id")
    target_sender = state.get("target_sender")
    reply_inst = state.get("reply_instruction")
    
    logger.info(f"Draft query details: target_id={target_id}, target_sender={target_sender}, instruction='{reply_inst}'")
    
    if not reply_inst:
        logger.warning("No reply instructions extracted.")
        return {"response": "I understand you want to reply, but I couldn't extract your reply instructions. Please tell me what to say."}
        
    emails = state.get("emails", [])
    if not emails:
        logger.info("No emails in state. Fetching recent emails from Gmail inbox to find target...")
        try:
            email_user = state.get("email_user")
            email_pass = state.get("email_pass")
            emails = fetch_unread_emails(email_user=email_user, email_pass=email_pass, limit=10)
        except Exception as e:
            logger.error(f"Error accessing inbox during reply drafting: {e}", exc_info=True)
            return {"response": f"Could not access your inbox to find the email: {str(e)}"}
            
    # Find matching email using helper
    selected_email = resolve_target_email(target_id, target_sender, emails)
                
    # Fallback to the latest email if no match found but unread emails exist
    if not selected_email and emails:
        selected_email = emails[0]
        logger.info(f"No exact match found. Falling back to the latest unread email: ID {selected_email['id']}")
        
    if not selected_email:
        logger.warning("No unread emails found to reply to.")
        return {"response": "I couldn't find any matching unread email in your inbox to reply to."}
        
    # Extract user name from environment or default to "Ayushi"
    user_name = os.getenv("USER_NAME", "Ayushi")
    email_user = os.getenv("EMAIL_USER", "")
    
    # Try to parse recipient's name from sender string (e.g., "John Doe <john@gmail.com>" -> "John")
    recipient_name = "there"
    sender_field = selected_email.get('sender', '')
    if sender_field:
        name_match = re.match(r'^([^<]+)', sender_field)
        if name_match:
            raw_name = name_match.group(1).strip().replace('"', '')
            if raw_name:
                recipient_name = raw_name.split()[0] # Take first name
                
    logger.info(f"Drafting email reply: sender={user_name}, recipient={recipient_name}")
    
    draft_prompt = (
        f"You are a professional email assistant. Draft a reply to the email below.\n\n"
        f"=== SENDER CONTEXT ===\n"
        f"Sender of this reply (You): {user_name} ({email_user})\n"
        f"Recipient of this reply: {recipient_name} ({sender_field})\n"
        f"Your instruction for drafting: \"{reply_inst}\"\n\n"
        f"=== ORIGINAL EMAIL TO REPLY TO ===\n"
        f"From: {sender_field}\n"
        f"Subject: {selected_email.get('subject', '')}\n"
        f"Body:\n{selected_email.get('body', '')}\n\n"
        f"=== INSTRUCTIONS FOR DRAFTING ===\n"
        f"1. Tone: Professional, warm, and context-appropriate.\n"
        f"2. Salutation: Start with a personal greeting, e.g., 'Hi {recipient_name},' or 'Hello {recipient_name},'.\n"
        f"3. Content: Address any points or queries from the original email using the user's instructions.\n"
        f"4. Sign-off: End with a professional closing (e.g., 'Best regards,') and sign off exactly as '{user_name}'.\n"
        f"5. NO PLACEHOLDERS: Do not use placeholders like '[Your Name]', '[Insert Date]', or '[Your Signature]'. Write real, complete text.\n"
        f"6. Output: Provide ONLY the final reply email body. Do not include subject lines, headers, or markdown notes."
    )
    
    try:
        logger.info("Calling ChatGroq to generate draft response...")
        draft_response = llm.invoke([HumanMessage(content=draft_prompt)])
        draft_text = draft_response.content.strip()
        logger.info("Successfully generated reply draft.")
        
        return {
            "emails": [selected_email], 
            "reply_draft": draft_text
        }
    except Exception as e:
        logger.error(f"Error during draft generation: {e}", exc_info=True)
        return {"response": f"Failed to draft a reply: {str(e)}"}

def send_email_node(state: EmailAgentState) -> dict:
    """
    Sends the drafted reply email using SMTP.
    """
    logger.info("NODE: send_email_node - Triggered.")
    if state.get("action") != "send":
        return {}
        
    email_user = state.get("email_user")
    email_pass = state.get("email_pass")
    emails = state.get("emails", [])
    reply_draft = state.get("reply_draft")
    
    if not reply_draft:
        logger.warning("No reply draft to send.")
        return {"response": "I couldn't find any active reply draft to send. Please draft one first!"}
        
    if not emails:
        logger.warning("No target email selected for sending reply.")
        return {"response": "I couldn't find which email this reply belongs to. Please draft a reply first."}
        
    target_email = emails[0]
    
    try:
        success = send_reply(
            to_email=target_email["sender"],
            original_subject=target_email["subject"],
            original_msg_id=target_email["message_id"],
            reply_body=reply_draft,
            email_user=email_user,
            email_pass=email_pass
        )
        if success:
            logger.info("Email sent successfully via send_email_node.")
            return {
                "response": "🚀 Email sent successfully!",
                "reply_draft": None  # Clear the draft after sending
            }
        else:
            raise Exception("SMTP send function returned False")
    except Exception as e:
        logger.error(f"Error in send_email_node: {e}", exc_info=True)
        return {"response": f"Failed to send email: {str(e)}"}

def delete_email_node(state: EmailAgentState) -> dict:
    """
    Deletes the target email by moving it to the trash.
    """
    logger.info("NODE: delete_email_node - Triggered.")
    if state.get("action") != "delete":
        return {}
        
    target_id = state.get("target_email_id")
    target_sender = state.get("target_sender")
    email_user = state.get("email_user")
    email_pass = state.get("email_pass")
    emails = state.get("emails", [])
    
    selected_email = resolve_target_email(target_id, target_sender, emails)
            
    if not selected_email:
        return {"response": "I couldn't identify which email you want to delete. Please specify the email ID or sender."}
        
    try:
        delete_email_by_id(selected_email["id"], email_user=email_user, email_pass=email_pass)
        # Filter out the deleted email from the list
        updated_emails = [e for e in emails if e["id"] != selected_email["id"]]
        logger.info(f"Email ID {selected_email['id']} successfully deleted.")
        return {
            "emails": updated_emails,
            "response": f"🗑️ Moved email from **{selected_email['sender']}** with subject *'{selected_email['subject']}'* to Trash."
        }
    except Exception as e:
        logger.error(f"Error in delete_email_node: {e}", exc_info=True)
        return {"response": f"Failed to delete email: {str(e)}"}

def format_output_node(state: EmailAgentState) -> dict:
    """
    Formats the final response based on the action taken.
    """
    logger.info("NODE: format_output_node - Triggered.")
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
            resp = state.get("response", "Draft reply process failed.")
            return {"response": resp}
            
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
        
    elif action in ("send", "delete"):
        resp = state.get("response", "Action completed successfully.")
        return {"response": resp}
        
    elif action == "other":
        resp = state.get("response", "I can help you check unread emails or draft replies. Try asking 'check for mails'!")
        return {"response": resp}
        
    return {}

# -----------------------------
# 3) Workflow Router Decision
# -----------------------------

def route_action(state: EmailAgentState) -> Literal["fetch_emails", "draft_reply", "send_email", "delete_email", "format_output"]:
    action = state.get("action")
    logger.info(f"ROUTER: Routing action decision based on: '{action}'")
    if action == "check":
        return "fetch_emails"
    elif action == "reply":
        return "draft_reply"
    elif action == "send":
        return "send_email"
    elif action == "delete":
        return "delete_email"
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
graph.add_node("send_email", send_email_node)
graph.add_node("delete_email", delete_email_node)
graph.add_node("format_output", format_output_node)

# Build connections
graph.add_edge(START, "parse_intent")
graph.add_conditional_edges(
    "parse_intent",
    route_action,
    {
        "fetch_emails": "fetch_emails",
        "draft_reply": "draft_reply",
        "send_email": "send_email",
        "delete_email": "delete_email",
        "format_output": "format_output"
    }
)
graph.add_edge("fetch_emails", "summarize_emails")
graph.add_edge("summarize_emails", "format_output")
graph.add_edge("draft_reply", "format_output")
graph.add_edge("send_email", "format_output")
graph.add_edge("delete_email", "format_output")
graph.add_edge("format_output", END)

email_agent = graph.compile()
logger.info("LangGraph Email Agent workflow compiled successfully.")

