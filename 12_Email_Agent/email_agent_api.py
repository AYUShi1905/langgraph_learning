import os
import uuid
from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pymongo import MongoClient
from dotenv import load_dotenv

# Import utilities and agent logic
from email_utils import fetch_unread_emails, send_reply
from email_agent_backend import email_agent

# Ensure we load env variables from the root .env file
load_dotenv(dotenv_path="../.env")

app = FastAPI(title="AI Email Assistant API")

# Initialize MongoDB client
MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    raise ValueError("MONGO_URI must be configured in environment or .env file.")
db_client = MongoClient(MONGO_URI)
db = db_client["email_agent_db"]
sessions_col = db["sessions"]

# Pydantic models for request bodies
class CheckEmailsRequest(BaseModel):
    thread_id: str = None  # If not provided, we will generate one

class DraftReplyRequest(BaseModel):
    thread_id: str
    email_id: str
    reply_instruction: str

class SendReplyRequest(BaseModel):
    thread_id: str
    approve: bool

@app.post("/emails/check")
def api_check_emails(req: CheckEmailsRequest):
    """
    Step 1: Check inbox, retrieve unread emails, auto-summarize long ones,
    and persist results in MongoDB under a thread_id.
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    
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
            "response": ""
        })
        
        emails = result.get("emails", [])
        
        # Save state to MongoDB
        sessions_col.update_one(
            {"thread_id": thread_id},
            {
                "$set": {
                    "thread_id": thread_id,
                    "emails": emails,
                    "reply_draft": None,
                    "status": "waiting_for_user_selection",
                    "last_updated": datetime.utcnow()
                }
            },
            upsert=True
        )
        
        return {
            "thread_id": thread_id,
            "status": "waiting_for_user_selection",
            "emails": emails,
            "agent_response": result.get("response", "")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to check emails: {str(e)}")

@app.post("/emails/draft")
def api_draft_reply(req: DraftReplyRequest):
    """
    Step 2: Generate a reply draft based on user-selected email ID and instructions.
    Saves the drafted text to MongoDB.
    """
    # Retrieve session state from MongoDB
    session = sessions_col.find_one({"thread_id": req.thread_id})
    if not session:
        raise HTTPException(status_code=404, detail="Session thread not found.")
        
    emails = session.get("emails", [])
    if not emails:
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
        raise HTTPException(status_code=404, detail=f"Email with ID/sender '{req.email_id}' not found in session.")
        
    try:
        # Run drafting flow using agent backend
        result = email_agent.invoke({
            "user_query": f"reply to email {req.email_id} instruction: {req.reply_instruction}",
            "emails": emails,
            "action": "reply",
            "target_email_id": req.email_id,
            "target_sender": None,
            "reply_instruction": req.reply_instruction,
            "reply_draft": None,
            "response": ""
        })
        
        reply_draft = result.get("reply_draft")
        if not reply_draft:
            raise Exception("Agent failed to generate a reply draft.")
            
        # Update MongoDB with the draft and select the specific email we are replying to
        sessions_col.update_one(
            {"thread_id": req.thread_id},
            {
                "$set": {
                    "reply_draft": reply_draft,
                    "target_email": selected_email,
                    "status": "waiting_for_send_approval",
                    "last_updated": datetime.utcnow()
                }
            }
        )
        
        return {
            "thread_id": req.thread_id,
            "status": "waiting_for_send_approval",
            "reply_draft": reply_draft,
            "recipient": selected_email.get("sender"),
            "subject": f"Re: {selected_email.get('subject')}"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to draft reply: {str(e)}")

@app.post("/emails/send")
def api_send_reply(req: SendReplyRequest):
    """
    Step 3: Human Approval Gate. Dispatches the email if approved, and updates status.
    """
    if not req.approve:
        return {"thread_id": req.thread_id, "status": "cancelled", "message": "Sending cancelled by user."}
        
    session = sessions_col.find_one({"thread_id": req.thread_id})
    if not session:
        raise HTTPException(status_code=404, detail="Session thread not found.")
        
    reply_draft = session.get("reply_draft")
    target_email = session.get("target_email")
    status = session.get("status")
    
    if not reply_draft or not target_email:
        raise HTTPException(status_code=400, detail="No active draft found to send. Please draft first.")
        
    if status == "sent":
        return {"thread_id": req.thread_id, "status": "already_sent", "message": "This email reply has already been sent."}
        
    try:
        success = send_reply(
            to_email=target_email["sender"],
            original_subject=target_email["subject"],
            original_msg_id=target_email["message_id"],
            reply_body=reply_draft
        )
        
        if success:
            sessions_col.update_one(
                {"thread_id": req.thread_id},
                {
                    "$set": {
                        "status": "sent",
                        "last_updated": datetime.utcnow()
                    }
                }
            )
            return {"thread_id": req.thread_id, "status": "sent", "message": "Email sent successfully!"}
        else:
            raise Exception("SMTP send function failed.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to send email: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI server...")
    uvicorn.run("email_agent_api:app", host="127.0.0.1", port=8000, reload=True)

