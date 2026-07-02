# Multi-User Isolation & Security Plan

This document outlines the architectural plan for transitioning the **AI Email Assistant** from a single-user system (sharing global configurations) to a secure, multi-tenant platform. This configuration guarantees that each user can only access their own emails and session threads.

---

## 1. Database Schema Changes (MongoDB)

Currently, the `sessions` collection stores documents using only `thread_id` as the lookup key. We will extend this structure and introduce a new `users` collection.

### A. New `users` Collection
Used to map users to their personal email accounts and securely store credentials (or OAuth tokens).
```json
{
  "_id": "ObjectId",
  "user_id": "ayushi_101",
  "email": "ayushi@gmail.com",
  "enc_app_password": "AES_ENCRYPTED_APP_PASSWORD_STRING",
  "created_at": "2026-07-02T12:00:00Z"
}
```

### B. Updated `sessions` Collection
Every session thread will be scoped by a compound key consisting of both `user_id` and `thread_id`.
```json
{
  "_id": "ObjectId",
  "user_id": "ayushi_101",
  "thread_id": "673f8a49-9d56-4c31-97b7-6aef88e0e290",
  "emails": [
    {
      "id": "25",
      "message_id": "<abc1234@mail.gmail.com>",
      "subject": "Project Status Update",
      "sender": "John Doe <john.doe@gmail.com>",
      "date": "Thu, 2 Jul 2026 10:00:00 -0400",
      "body": "Hi, please send me the latest metrics.",
      "word_count": 8,
      "summary": null
    }
  ],
  "reply_draft": null,
  "target_email": null,
  "status": "waiting_for_user_selection",
  "last_updated": "2026-07-02T12:05:00Z"
}
```

---

## 2. Dynamic Credentials & Email Integrations (`app/utils.py`)

Currently, functions like `connect_imap` and `send_reply` load environment variables globally. We will decouple these utilities to accept user-specific configuration dynamically.

```python
def connect_imap(email_user: str, email_pass: str) -> imaplib.IMAP4_SSL:
    """
    Establishes a connection to the IMAP server using user-supplied credentials.
    """
    logger.info(f"Connecting to imap.gmail.com as {email_user}...")
    mail = imaplib.IMAP4_SSL("imap.gmail.com")
    mail.login(email_user, email_pass)
    return mail

def send_reply(
    email_user: str,
    email_pass: str,
    to_email: str,
    original_subject: str,
    original_msg_id: str,
    reply_body: str
) -> bool:
    """
    Sends SMTP reply using dynamically passed user credentials.
    """
    # Construction and SMTP connection logic...
```

---

## 3. Backend API Route Isolation (`app/api.py`)

All FastAPI Pydantic request models will be updated to require a `user_id`. Any database queries must use both `user_id` and `thread_id` to enforce ownership.

### A. Updated Pydantic Schema Example
```python
class CheckEmailsRequest(BaseModel):
    user_id: str
    thread_id: str = None  # Generates a new thread if omitted
```

### B. Isolated Endpoint Example
```python
@app.post("/emails/check")
def api_check_emails(req: CheckEmailsRequest) -> dict:
    # 1. Fetch user credentials from MongoDB user database
    user_profile = db.users.find_one({"user_id": req.user_id})
    if not user_profile:
        raise HTTPException(status_code=404, detail="User profile not found")
    
    # 2. Decrypt credentials securely
    email_user = user_profile["email"]
    email_pass = decrypt_password(user_profile["enc_app_password"])

    # 3. Retrieve thread data belonging ONLY to this user
    thread_id = req.thread_id or str(uuid.uuid4())
    
    # 4. Invoke Agent workflow (passing dynamic credentials) and save to MongoDB
    ...
```

---

## 4. Frontend Workspace Separation (`frontend/app.py`)

To distinguish users in the user interface, we will modify the Streamlit frontend:

1. **User Login/Identifier Field**: Include a configuration panel or input in the sidebar for `User ID` (or login interface).
2. **State Management**: Persist the `user_id` in `st.session_state.user_id`.
3. **API Headers / Payload Integration**: Include the active `user_id` inside all request payloads sent to the backend endpoints (`/emails/check`, `/emails/draft`, `/emails/send`, `/emails/delete`).
