import streamlit as st
import requests
import uuid

# Backend FastAPI URL
API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="AI Email Assistant",
    page_icon="✉️",
    layout="wide"
)

# -------------------------------------------------------------
# Session State Initialization
# -------------------------------------------------------------
if "user_id" not in st.session_state:
    st.session_state.user_id = "default_user"

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "emails" not in st.session_state:
    st.session_state.emails = []

if "selected_email" not in st.session_state:
    st.session_state.selected_email = None

if "draft_reply" not in st.session_state:
    st.session_state.draft_reply = None

# Title
st.title("✉️ AI Email Assistant")
st.caption(f"Active User: `{st.session_state.user_id}` | Session Thread ID: `{st.session_state.thread_id}` (Synced with MongoDB)")

# -------------------------------------------------------------
# Sidebar Configuration
# -------------------------------------------------------------
st.sidebar.header("User Settings")

# User ID input to enable dynamic user isolation
user_id_input = st.sidebar.text_input("User ID", value=st.session_state.user_id)
if user_id_input != st.session_state.user_id:
    st.session_state.user_id = user_id_input
    # Reset thread context on user change to prevent state leakage
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.emails = []
    st.session_state.selected_email = None
    st.session_state.draft_reply = None
    st.rerun()

# Expandable email configuration for the selected User ID
with st.sidebar.expander("⚙️ Configure Gmail Credentials"):
    cfg_email = st.text_input("Gmail Address", placeholder="e.g. user@gmail.com")
    cfg_password = st.text_input("Gmail App Password", type="password", placeholder="16-character app password")
    if st.button("Save Credentials", use_container_width=True):
        if not cfg_email or not cfg_password:
            st.error("Please fill in both fields.")
        else:
            with st.spinner("Configuring..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/users/configure",
                        json={
                            "user_id": st.session_state.user_id,
                            "email_user": cfg_email,
                            "email_pass": cfg_password
                        }
                    )
                    if response.status_code == 200:
                        st.success("Credentials saved successfully!")
                    else:
                        st.error(f"Failed to configure: {response.json().get('detail')}")
                except Exception as e:
                    st.error(f"Error connecting to backend: {str(e)}")

if st.sidebar.button("Reset Session / New Thread", use_container_width=True):
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.emails = []
    st.session_state.selected_email = None
    st.session_state.draft_reply = None
    st.rerun()

st.sidebar.markdown(
    """
    ### How to use:
    1. Enter your custom **User ID** (e.g. your name).
    2. Expand **Configure Gmail Credentials** to save your Gmail account detail.
    3. Click **Fetch Unread Emails** to load the inbox.
    4. Click **Reply** to open the reply composer, or click **Delete** to move it to Trash.
    """
)

# -------------------------------------------------------------
# Step 1: Fetch Emails
# -------------------------------------------------------------
if st.button("🔄 Fetch Unread Emails", type="primary", use_container_width=True):
    with st.spinner("Fetching and summarizing unread emails..."):
        try:
            response = requests.post(
                f"{API_BASE_URL}/emails/check",
                json={
                    "user_id": st.session_state.user_id,
                    "thread_id": st.session_state.thread_id
                }
            )
            if response.status_code == 200:
                data = response.json()
                st.session_state.emails = data.get("emails", [])
                st.session_state.draft_reply = None  # Clear previous draft
                st.session_state.selected_email = None
                if not st.session_state.emails:
                    st.success("🎉 You have no unread emails!")
                else:
                    st.success(f"Loaded {len(st.session_state.emails)} unread email(s) successfully.")
            else:
                st.error(f"Error fetching emails: {response.json().get('detail')}")
        except Exception as e:
            st.error(f"Could not connect to FastAPI server: {str(e)}")

# Display Emails List
if st.session_state.emails:
    st.write("---")
    st.subheader("📬 Unread Inbox")
    
    for email in st.session_state.emails:
        with st.container(border=True):
            col1, col2 = st.columns([4, 1])
            
            with col1:
                st.write(f"**From:** {email['sender']}")
                st.write(f"**Subject:** {email['subject']}")
                st.write(f"**Date:** {email['date']} | **Words:** {email['word_count']}")
            
            with col2:
                # Reply Selection Button
                if st.button("✍️ Reply", key=f"btn_{email['id']}", use_container_width=True):
                    st.session_state.selected_email = email
                    st.session_state.draft_reply = None  # Reset draft editor
                
                # Delete Email Popover for Confirmation
                with st.popover("🗑️ Delete", use_container_width=True):
                    st.write("⚠️ **Are you sure you want to move this email to Gmail Trash?**")
                    if st.button("Yes, Delete", key=f"confirm_delete_{email['id']}", type="primary", use_container_width=True):
                        with st.spinner("Deleting email..."):
                            try:
                                response = requests.post(
                                    f"{API_BASE_URL}/emails/delete",
                                    json={
                                        "user_id": st.session_state.user_id,
                                        "thread_id": st.session_state.thread_id,
                                        "email_id": email["id"]
                                    }
                                )
                                if response.status_code == 200:
                                    data = response.json()
                                    # Update session emails directly from response
                                    st.session_state.emails = data.get("emails", [])
                                    # If the currently selected email was deleted, reset selection
                                    if st.session_state.selected_email and str(st.session_state.selected_email.get("id")) == str(email["id"]):
                                        st.session_state.selected_email = None
                                        st.session_state.draft_reply = None
                                    st.toast("🗑️ Email successfully deleted!")
                                    st.rerun()
                                else:
                                    st.error(f"Failed to delete: {response.json().get('detail')}")
                            except Exception as e:
                                st.error(f"Error connecting to backend: {str(e)}")

            # If the email contains an AI-generated summary, show it
            if email.get("summary"):
                st.info(f"**AI Summary:**\n{email['summary']}")
            
            # Collapsible full body
            with st.expander("Show Full Email Content"):
                st.code(email["body"], language="text")

# -------------------------------------------------------------
# Step 2: Drafting & Composer Section
# -------------------------------------------------------------
if st.session_state.selected_email:
    st.write("---")
    selected = st.session_state.selected_email
    st.subheader(f"💬 Replying to: {selected['sender']}")
    st.info(f"**Subject:** Re: {selected['subject']}")
    
    # Text input for drafting instructions
    instruction = st.text_area(
        "What do you want to say in your reply?",
        placeholder="e.g. Tell them thank you for the documents and that I will review them tomorrow morning.",
        key="composer_instruction"
    )
    
    col_draft, col_cancel = st.columns(2)
    
    with col_draft:
        if st.button("🤖 Generate Draft Reply", type="primary", use_container_width=True):
            if not instruction.strip():
                st.warning("Please type your instructions first!")
            else:
                with st.spinner("Drafting response..."):
                    try:
                        response = requests.post(
                            f"{API_BASE_URL}/emails/draft",
                            json={
                                "user_id": st.session_state.user_id,
                                "thread_id": st.session_state.thread_id,
                                "email_id": selected["id"],
                                "reply_instruction": instruction
                            }
                        )
                        if response.status_code == 200:
                            st.session_state.draft_reply = response.json()
                            st.success("Draft generated successfully!")
                        else:
                            st.error(f"Failed to draft reply: {response.json().get('detail')}")
                    except Exception as e:
                        st.error(f"Error connecting to backend: {str(e)}")
                        
    with col_cancel:
        if st.button("Cancel", use_container_width=True):
            st.session_state.selected_email = None
            st.session_state.draft_reply = None
            st.rerun()

# -------------------------------------------------------------
# Step 3: Review Draft & Send
# -------------------------------------------------------------
if st.session_state.draft_reply:
    draft = st.session_state.draft_reply
    st.write("---")
    st.subheader("🔍 Review Drafted Reply")
    
    # Display preview card of the outgoing email
    with st.container(border=True):
        st.write(f"**To:** {draft['recipient']}")
        st.write(f"**Subject:** {draft['subject']}")
        st.write("**Message Body:**")
        st.code(draft["reply_draft"], language="text")
        
    col_send, col_discard = st.columns(2)
    
    with col_send:
        if st.button("🚀 Confirm & Send Email", type="primary", use_container_width=True):
            with st.spinner("Sending email..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/emails/send",
                        json={
                            "user_id": st.session_state.user_id,
                            "thread_id": st.session_state.thread_id,
                            "approve": True
                        }
                    )
                    if response.status_code == 200:
                        st.balloons()
                        st.success("🎉 Email sent successfully!")
                        # Clear states
                        st.session_state.emails = []
                        st.session_state.selected_email = None
                        st.session_state.draft_reply = None
                    else:
                        st.error(f"Failed to send email: {response.json().get('detail')}")
                except Exception as e:
                    st.error(f"Error connecting to backend: {str(e)}")
                    
    with col_discard:
        if st.button("🗑️ Discard Draft", use_container_width=True):
            st.session_state.draft_reply = None
            st.rerun()
