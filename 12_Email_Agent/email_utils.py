import imaplib
import smtplib
import email
from email.policy import default
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import decode_header
import os
import re
from dotenv import load_dotenv

load_dotenv()

# We expect EMAIL_USER and EMAIL_APP_PASSWORD in .env
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")

def decode_mime_header(header_value):
    if not header_value:
        return ""
    try:
        decoded_parts = decode_header(header_value)
        header_text = []
        for part, encoding in decoded_parts:
            if isinstance(part, bytes):
                header_text.append(part.decode(encoding or "utf-8", errors="ignore"))
            else:
                header_text.append(str(part))
        return "".join(header_text)
    except Exception:
        return str(header_value)

def connect_imap():
    email_user = os.getenv("EMAIL_USER")
    email_pass = os.getenv("EMAIL_APP_PASSWORD")
    if not email_user or not email_pass:
        raise ValueError("EMAIL_USER and EMAIL_APP_PASSWORD must be configured in environment or .env file.")
    
    mail = imaplib.IMAP4_SSL("imap.gmail.com")
    mail.login(email_user, email_pass)
    return mail

def fetch_unread_emails(limit=5):
    """
    Fetches the latest unread emails from the inbox.
    Returns a list of dicts: [{id, message_id, subject, from, date, body}]
    """
    mail = connect_imap()
    try:
        mail.select("INBOX")
        
        # Search for UNSEEN (unread) emails
        status, messages = mail.search(None, "UNSEEN")
        if status != "OK" or not messages[0]:
            return []
        
        email_ids = messages[0].split()
        # Get the latest unread emails (slice from the end)
        latest_email_ids = email_ids[-limit:]
        
        unread_emails = []
        
        for e_id in reversed(latest_email_ids):
            # Fetch the email body and headers
            status, msg_data = mail.fetch(e_id, "(RFC822)")
            if status != "OK":
                continue
            
            raw_email = msg_data[0][1]
            msg = email.message_from_bytes(raw_email, policy=default)
            
            # Extract headers and decode MIME encoding
            subject = decode_mime_header(msg.get("Subject", "(No Subject)"))
            sender = decode_mime_header(msg.get("From", "(Unknown Sender)"))
            date = msg.get("Date", "")
            message_id = msg.get("Message-ID", "")
            
            # Extract the text body
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    content_type = part.get_content_type()
                    content_disposition = str(part.get("Content-Disposition"))
                    
                    if content_type == "text/plain" and "attachment" not in content_disposition:
                        payload = part.get_payload(decode=True)
                        charset = part.get_content_charset() or "utf-8"
                        body = payload.decode(charset, errors="ignore")
                        break
                else:
                    # Fallback to text/html if text/plain is missing
                    for part in msg.walk():
                        content_type = part.get_content_type()
                        content_disposition = str(part.get("Content-Disposition"))
                        if content_type == "text/html" and "attachment" not in content_disposition:
                            payload = part.get_payload(decode=True)
                            charset = part.get_content_charset() or "utf-8"
                            html_content = payload.decode(charset, errors="ignore")
                            # Strip basic HTML tags for readable plain text
                            body = re.sub(r"<[^<]+?>", "", html_content)
                            break
            else:
                payload = msg.get_payload(decode=True)
                charset = msg.get_content_charset() or "utf-8"
                body = payload.decode(charset, errors="ignore")
            
            # Clean up body whitespace
            body = body.strip()
            
            unread_emails.append({
                "id": e_id.decode("utf-8"),
                "message_id": message_id,
                "subject": subject,
                "sender": sender,
                "date": date,
                "body": body
            })
            
        return unread_emails
    finally:
        try:
            mail.logout()
        except Exception:
            pass

def send_reply(to_email, original_subject, original_msg_id, reply_body):
    """
    Sends a reply to an email using SMTP.
    Automatically formats Subject (Re:) and handles threading headers (In-Reply-To, References).
    """
    email_user = os.getenv("EMAIL_USER")
    email_pass = os.getenv("EMAIL_APP_PASSWORD")
    if not email_user or not email_pass:
        raise ValueError("EMAIL_USER and EMAIL_APP_PASSWORD must be configured in environment or .env file.")
        
    subject = original_subject
    if not subject.lower().startswith("re:"):
        subject = f"Re: {subject}"
        
    msg = MIMEMultipart()
    msg["From"] = email_user
    msg["To"] = to_email
    msg["Subject"] = subject
    
    # Threading headers to keep the reply in the same email chain
    if original_msg_id:
        msg["In-Reply-To"] = original_msg_id
        msg["References"] = original_msg_id
        
    msg.attach(MIMEText(reply_body, "plain"))
    
    # Connect and send via Gmail SSL SMTP
    server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
    try:
        server.login(email_user, email_pass)
        server.send_message(msg)
        return True
    finally:
        server.quit()
