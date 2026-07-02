import os
import uuid
import logging
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pymongo import MongoClient
from dotenv import load_dotenv, find_dotenv


# Configure basic logging for the API to output to console/stdout
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("email_agent.api")

# Load environment variables robustly at startup
dotenv_path = find_dotenv()
if dotenv_path:
    logger.info(f"Loading env from {dotenv_path}")
    load_dotenv(dotenv_path)
else:
    logger.warning("No .env file found by find_dotenv() in API startup")

# Updated imports to use the new package structure
from app.utils import fetch_unread_emails, send_reply, delete_email_by_id
from app.backend import email_agent

app = FastAPI(title="AI Email Assistant API")

# Initialize MongoDB client
MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    logger.error("MONGO_URI is missing from environment/env files.")
    raise ValueError("MONGO_URI must be configured in environment or .env file.")

logger.info("Connecting to MongoDB...")
db_client = MongoClient(MONGO_URI)
db = db_client["email_agent_db"]
sessions_col = db["sessions"]
users_col = db["users"]
logger.info("Connected to MongoDB successfully.")

# -------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------
def get_user_credentials(user_id: str) -> tuple:
    """
    Retrieves the email credentials for a specific user.
    Falls back to environment variables if not configured in database.

    Parameters:
    user_id (str): The unique identifier of the user.

    Returns:
    tuple: (email_user, email_pass) which can be None if not set.
    """
    logger.info(f"Retrieving credentials for user: {user_id}")
    user_profile = users_col.find_one({"user_id": user_id})
    if user_profile:
        logger.info(f"Found database credentials for user: {user_id}")
        return user_profile.get("email_user"), user_profile.get("email_pass")
    
    logger.info(f"No database credentials found for user: {user_id}. Falling back to default env variables.")
    email_user = os.getenv("EMAIL_USER")
    email_pass = os.getenv("EMAIL_APP_PASSWORD")
    return email_user, email_pass

# -------------------------------------------------------------
# Pydantic Request Models
# -------------------------------------------------------------
class ConfigureUserRequest(BaseModel):
    user_id: str
    email_user: str
    email_pass: str

class CheckEmailsRequest(BaseModel):
    user_id: str
    thread_id: str = None  # If not provided, we will generate one

class DraftReplyRequest(BaseModel):
    user_id: str
    thread_id: str
    email_id: str
    reply_instruction: str

class SendReplyRequest(BaseModel):
    user_id: str
    thread_id: str
    approve: bool

class DeleteEmailRequest(BaseModel):
    user_id: str
    thread_id: str
    email_id: str

# -------------------------------------------------------------
# API Endpoints
# -------------------------------------------------------------
@app.post("/users/configure")
def api_configure_user(req: ConfigureUserRequest) -> dict:
    """
    Configures or updates email credentials for a specific user ID.
    """
    logger.info(f"API /users/configure - Configuring credentials for user: {req.user_id}")
    try:
        users_col.update_one(
            {"user_id": req.user_id},
            {
                "$set": {
                    "user_id": req.user_id,
                    "email_user": req.email_user,
                    "email_pass": req.email_pass,
                    "last_updated": datetime.utcnow()
                }
            },
            upsert=True
        )
        logger.info(f"API /users/configure - Successfully configured user: {req.user_id}")
        return {
            "user_id": req.user_id,
            "status": "success",
            "message": "Credentials configured successfully."
        }
    except Exception as e:
        logger.error(f"API /users/configure - Failed to configure user: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to configure credentials: {str(e)}")

@app.post("/emails/check")
def api_check_emails(req: CheckEmailsRequest) -> dict:
    """
    Step 1: Check inbox, retrieve unread emails, auto-summarize long ones,
    and persist results in MongoDB under a thread_id and user_id.
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    logger.info(f"API /emails/check - Initiating check for user: {req.user_id}, thread: {thread_id}")
    
    email_user, email_pass = get_user_credentials(req.user_id)
    if not email_user or not email_pass:
        logger.error("Email credentials are not configured and default env variables are missing.")
        raise HTTPException(
            status_code=400,
            detail="Email credentials not configured. Please use /users/configure first."
        )
    
    try:
        # Run check command through agent
        result = email_agent.invoke({
            "user_query": "please check for new mails",
            "emails": [],
            "action": "check",
            "target_email_id": None,
            "target_sender": None,
            "reply_instruction": None,
            "reply_draft": None,
            "response": "",
            "email_user": email_user,
            "email_pass": email_pass
        })
        
        emails = result.get("emails", [])
        
        # Save state to MongoDB scoped by user_id
        sessions_col.update_one(
            {"user_id": req.user_id, "thread_id": thread_id},
            {
                "$set": {
                    "user_id": req.user_id,
                    "thread_id": thread_id,
                    "emails": emails,
                    "reply_draft": None,
                    "status": "waiting_for_user_selection",
                    "last_updated": datetime.utcnow()
                }
            },
            upsert=True
        )
        logger.info(f"API /emails/check - Successfully saved state to MongoDB. Found {len(emails)} unread emails.")
        
        return {
            "thread_id": thread_id,
            "status": "waiting_for_user_selection",
            "emails": emails,
            "agent_response": result.get("response", "")
        }
        
    except Exception as e:
        logger.error(f"API /emails/check - Failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to check emails: {str(e)}")

@app.post("/emails/draft")
def api_draft_reply(req: DraftReplyRequest) -> dict:
    """
    Step 2: Generate a reply draft based on user-selected email ID and instructions.
    Saves the drafted text to MongoDB.
    """
    logger.info(f"API /emails/draft - Initiating draft for user: {req.user_id}, thread: {req.thread_id}, email_id: {req.email_id}")
    
    email_user, email_pass = get_user_credentials(req.user_id)
    if not email_user or not email_pass:
        logger.error("Email credentials are not configured and default env variables are missing.")
        raise HTTPException(status_code=400, detail="Email credentials not configured.")
        
    # Retrieve session state from MongoDB scoped by user_id
    session = sessions_col.find_one({"user_id": req.user_id, "thread_id": req.thread_id})
    if not session:
        logger.warning(f"API /emails/draft - Session thread '{req.thread_id}' not found.")
        raise HTTPException(status_code=404, detail="Session thread not found.")
        
    emails = session.get("emails", [])
    if not emails:
        logger.warning(f"API /emails/draft - No emails exist in MongoDB session '{req.thread_id}'.")
        raise HTTPException(status_code=400, detail="No emails found in this session. Please check emails first.")
        
    # Find target email in the stored session (by ID or by Sender name/email)
    selected_email = None
    for em in emails:
        if str(em.get("id")) == str(req.email_id):
            selected_email = em
            break
        elif req.email_id.lower() in em.get("sender", "").lower():
            selected_email = em
            break
            
    if not selected_email:
        logger.warning(f"API /emails/draft - Target email ID/sender '{req.email_id}' not found in session emails.")
        raise HTTPException(status_code=404, detail=f"Email with ID/sender '{req.email_id}' not found in session.")
        
    try:
        # Run drafting flow using agent backend
        logger.info("API /emails/draft - Invoking LangGraph draft workflow...")
        result = email_agent.invoke({
            "user_query": f"reply to email {req.email_id} instruction: {req.reply_instruction}",
            "emails": emails,
            "action": "reply",
            "target_email_id": req.email_id,
            "target_sender": None,
            "reply_instruction": req.reply_instruction,
            "reply_draft": None,
            "response": "",
            "email_user": email_user,
            "email_pass": email_pass
        })
        
        reply_draft = result.get("reply_draft")
        if not reply_draft:
            # Extract and raise the specific error message generated by the agent
            error_response = result.get("response", "Agent failed to generate a reply draft.")
            logger.error(f"API /emails/draft - Drafting failed: {error_response}")
            raise Exception(error_response)
            
        # Update MongoDB with the draft and select the specific email we are replying to
        sessions_col.update_one(
            {"user_id": req.user_id, "thread_id": req.thread_id},
            {
                "$set": {
                    "reply_draft": reply_draft,
                    "target_email": selected_email,
                    "status": "waiting_for_send_approval",
                    "last_updated": datetime.utcnow()
                }
            }
        )
        logger.info("API /emails/draft - Draft generated successfully. Status: waiting_for_send_approval")
        
        return {
            "thread_id": req.thread_id,
            "status": "waiting_for_send_approval",
            "reply_draft": reply_draft,
            "recipient": selected_email.get("sender"),
            "subject": f"Re: {selected_email.get('subject')}"
        }
        
    except Exception as e:
        logger.error(f"API /emails/draft - Failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to draft reply: {str(e)}")

@app.post("/emails/send")
def api_send_reply(req: SendReplyRequest) -> dict:
    """
    Step 3: Human Approval Gate. Dispatches the email if approved, and updates status.
    """
    logger.info(f"API /emails/send - Initiating send request for user: {req.user_id}, thread: {req.thread_id}")
    if not req.approve:
        logger.info("API /emails/send - Send request cancelled by user.")
        return {"thread_id": req.thread_id, "status": "cancelled", "message": "Sending cancelled by user."}
        
    email_user, email_pass = get_user_credentials(req.user_id)
    if not email_user or not email_pass:
        raise HTTPException(status_code=400, detail="Email credentials not configured.")

    session = sessions_col.find_one({"user_id": req.user_id, "thread_id": req.thread_id})
    if not session:
        logger.warning(f"API /emails/send - Session thread '{req.thread_id}' not found.")
        raise HTTPException(status_code=404, detail="Session thread not found.")
        
    reply_draft = session.get("reply_draft")
    target_email = session.get("target_email")
    status = session.get("status")
    
    if not reply_draft or not target_email:
        logger.warning("API /emails/send - Send attempted, but reply_draft or target_email is missing.")
        raise HTTPException(status_code=400, detail="No active draft found to send. Please draft first.")
        
    if status == "sent":
        logger.info("API /emails/send - Email has already been sent in a previous request.")
        return {"thread_id": req.thread_id, "status": "already_sent", "message": "This email reply has already been sent."}
        
    try:
        logger.info(f"API /emails/send - Sending SMTP message to: {target_email['sender']}")
        success = send_reply(
            to_email=target_email["sender"],
            original_subject=target_email["subject"],
            original_msg_id=target_email["message_id"],
            reply_body=reply_draft,
            email_user=email_user,
            email_pass=email_pass
        )
        
        if success:
            sessions_col.update_one(
                {"user_id": req.user_id, "thread_id": req.thread_id},
                {
                    "$set": {
                        "status": "sent",
                        "last_updated": datetime.utcnow()
                    }
                }
            )
            logger.info("API /emails/send - Email sent successfully and database status updated to 'sent'.")
            return {"thread_id": req.thread_id, "status": "sent", "message": "Email sent successfully!"}
        else:
            raise Exception("SMTP send function failed.")
            
    except Exception as e:
        logger.error(f"API /emails/send - Failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to send email: {str(e)}")

@app.post("/emails/delete")
def api_delete_email(req: DeleteEmailRequest) -> dict:
    """
    Step 4: Delete an unwanted email. Moves it to Gmail's Trash folder via IMAP
    and removes it from the stored session emails in MongoDB.
    """
    logger.info(f"API /emails/delete - Initiating deletion for user: {req.user_id}, thread: {req.thread_id}, email_id: {req.email_id}")
    
    email_user, email_pass = get_user_credentials(req.user_id)
    if not email_user or not email_pass:
        raise HTTPException(status_code=400, detail="Email credentials not configured.")

    session = sessions_col.find_one({"user_id": req.user_id, "thread_id": req.thread_id})
    if not session:
        logger.warning(f"API /emails/delete - Session thread '{req.thread_id}' not found.")
        raise HTTPException(status_code=404, detail="Session thread not found.")
        
    try:
        # Move email to trash via IMAP
        delete_email_by_id(req.email_id, email_user=email_user, email_pass=email_pass)
        
        # Filter out the deleted email from the session list
        emails = session.get("emails", [])
        updated_emails = [e for e in emails if str(e.get("id")) != str(req.email_id)]
        
        # If the deleted email was the target of an active draft, reset the draft status
        target_email = session.get("target_email")
        reply_draft = session.get("reply_draft")
        status = session.get("status")
        
        if target_email and str(target_email.get("id")) == str(req.email_id):
            logger.info("Deleted email was active reply target. Resetting reply draft state.")
            target_email = None
            reply_draft = None
            status = "waiting_for_user_selection"
            
        # Save updated state to MongoDB
        sessions_col.update_one(
            {"user_id": req.user_id, "thread_id": req.thread_id},
            {
                "$set": {
                    "emails": updated_emails,
                    "target_email": target_email,
                    "reply_draft": reply_draft,
                    "status": status,
                    "last_updated": datetime.utcnow()
                }
            }
        )
        logger.info(f"API /emails/delete - Successfully deleted email {req.email_id} and updated database session.")
        
        return {
            "thread_id": req.thread_id,
            "status": status,
            "emails": updated_emails,
            "message": "Email successfully deleted."
        }
        
    except Exception as e:
        logger.error(f"API /emails/delete - Failed to delete email: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to delete email: {str(e)}")
