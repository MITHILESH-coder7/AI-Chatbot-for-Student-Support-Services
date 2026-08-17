import os
import sqlite3
import hashlib
import tempfile
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from gtts import gTTS
from streamlit_mic_recorder import speech_to_text

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("Groq API key not found. Please check your .env file.")
    st.stop()


st.set_page_config(
    page_title="AI Smart Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# FOLDERS
# ============================================================

os.makedirs("data", exist_ok=True)
os.makedirs("uploads", exist_ok=True)


DB_PATH = "data/chatbot.db"


# ============================================================
# DATABASE
# ============================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def init_database():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            user_message TEXT NOT NULL,
            assistant_message TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


init_database()


# ============================================================
# PASSWORD HASHING
# ============================================================

def hash_password(password):

    return hashlib.sha256(
        password.encode("utf-8")
    ).hexdigest()


# ============================================================
# USER FUNCTIONS
# ============================================================

def create_user(username, password):

    try:

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO users (username, password, created_at)
            VALUES (?, ?, ?)
            """,
            (
                username,
                hash_password(password),
                datetime.now().isoformat()
            )
        )

        conn.commit()
        conn.close()

        return True

    except sqlite3.IntegrityError:

        return False


def authenticate_user(username, password):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT id
        FROM users
        WHERE username = ? AND password = ?
        """,
        (
            username,
            hash_password(password)
        )
    )

    result = cursor.fetchone()

    conn.close()

    return result is not None


# ============================================================
# CHAT DATABASE
# ============================================================

def save_conversation(username, user_message, assistant_message):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO conversations
        (username, user_message, assistant_message, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (
            username,
            user_message,
            assistant_message,
            datetime.now().isoformat()
        )
    )

    conn.commit()
    conn.close()


def get_conversation_history(username):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT user_message, assistant_message, created_at
        FROM conversations
        WHERE username = ?
        ORDER BY id ASC
        """,
        (username,)
    )

    rows = cursor.fetchall()

    conn.close()

    return rows


def clear_saved_history(username):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM conversations
        WHERE username = ?
        """,
        (username,)
    )

    conn.commit()
    conn.close()


# ============================================================
# SESSION STATE
# ============================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""

if "language" not in st.session_state:
    st.session_state.language = "English"


# ============================================================
# LOGIN PAGE
# ============================================================

def login_page():

    st.title("🤖 AI Smart Assistant")

    st.subheader("Login / Create Account")

    tab1, tab2 = st.tabs([
        "🔐 Login",
        "📝 Create Account"
    ])

    with tab1:

        username = st.text_input(
            "Username",
            key="login_username"
        )

        password = st.text_input(
            "Password",
            type="password",
            key="login_password"
        )

        if st.button(
            "Login",
            use_container_width=True
        ):

            if not username or not password:

                st.warning(
                    "Please enter username and password."
                )

            elif authenticate_user(
                username,
                password
            ):

                st.session_state.logged_in = True
                st.session_state.username = username

                history = get_conversation_history(username)

                st.session_state.messages = []

                for user_msg, ai_msg, _ in history:

                    st.session_state.messages.append(
                        {
                            "role": "user",
                            "content": user_msg
                        }
                    )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": ai_msg
                        }
                    )

                st.rerun()

            else:

                st.error(
                    "Invalid username or password."
                )

    with tab2:

        new_username = st.text_input(
            "Choose Username",
            key="register_username"
        )

        new_password = st.text_input(
            "Choose Password",
            type="password",
            key="register_password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password",
            key="confirm_password"
        )

        if st.button(
            "Create Account",
            use_container_width=True
        ):

            if not new_username or not new_password:

                st.warning(
                    "Please fill all fields."
                )

            elif new_password != confirm_password:

                st.error(
                    "Passwords do not match."
                )

            elif len(new_password) < 6:

                st.error(
                    "Password should contain at least 6 characters."
                )

            elif create_user(
                new_username,
                new_password
            ):

                st.success(
                    "Account created successfully. You can now login."
                )

            else:

                st.error(
                    "Username already exists."
                )


# ============================================================
# PDF PROCESSING
# ============================================================

def extract_pdf_text(uploaded_file):

    reader = PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def find_relevant_pdf_text(query, pdf_text):

    if not pdf_text:
        return ""

    paragraphs = [
        p.strip()
        for p in pdf_text.split("\n")
        if p.strip()
    ]

    query_words = set(
        query.lower().split()
    )

    scored = []

    for paragraph in paragraphs:

        paragraph_words = set(
            paragraph.lower().split()
        )

        score = len(
            query_words.intersection(paragraph_words)
        )

        if score > 0:

            scored.append(
                (
                    score,
                    paragraph
                )
            )

    scored.sort(
        reverse=True,
        key=lambda x: x[0]
    )

    selected = [
        item[1]
        for item in scored[:8]
    ]

    return "\n\n".join(selected)


# ============================================================
# GROQ MODEL
# ============================================================

model = ChatGroq(
    api_key=GROQ_API_KEY,
    model="openai/gpt-oss-120b",
    temperature=0.4
)


# ============================================================
# AI RESPONSE
# ============================================================

def generate_response(user_question):

    system_prompt = f"""
You are AI Smart Assistant.

You are helpful, accurate, polite and beginner-friendly.

The user's preferred language is:
{st.session_state.language}

If the user asks in Hindi or Hinglish,
you may answer naturally in Hindi/Hinglish.

If the user asks in English,
answer in English.

Give clear answers.
Use examples when useful.

Do not claim to know information that you do not know.
"""

    messages = [
        SystemMessage(
            content=system_prompt
        )
    ]

    # Add conversation memory
    for message in st.session_state.messages[-12:]:

        if message["role"] == "user":

            messages.append(
                HumanMessage(
                    content=message["content"]
                )
            )

        elif message["role"] == "assistant":

            messages.append(
                AIMessage(
                    content=message["content"]
                )
            )


    # PDF context
    if st.session_state.pdf_text:

        relevant_text = find_relevant_pdf_text(
            user_question,
            st.session_state.pdf_text
        )

        if relevant_text:

            messages.append(
                SystemMessage(
                    content=f"""
The user uploaded a PDF.

Relevant information from the PDF:

{relevant_text}

Use this information when answering the user's question.
If the answer cannot be found in the PDF, clearly say that.
"""
                )
            )


    messages.append(
        HumanMessage(
            content=user_question
        )
    )


    response = model.invoke(messages)

    return response.content


# ============================================================
# TEXT TO SPEECH
# ============================================================

def create_audio(text):

    try:

        audio_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp3"
        )

        tts = gTTS(
            text=text,
            lang="en"
        )

        tts.save(
            audio_file.name
        )

        return audio_file.name

    except Exception:

        return None


# ============================================================
# SIDEBAR
# ============================================================

def sidebar():

    with st.sidebar:

        st.title("⚙️ Settings")

        st.write(
            f"👤 **User:** {st.session_state.username}"
        )

        st.divider()

        st.session_state.language = st.selectbox(
            "🌐 Response Language",
            [
                "English",
                "Hindi",
                "Hinglish"
            ]
        )

        st.divider()

        st.subheader("📄 PDF Assistant")

        uploaded_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"]
        )

        if uploaded_file:

            if (
                st.session_state.pdf_name
                != uploaded_file.name
            ):

                with st.spinner(
                    "Reading PDF..."
                ):

                    st.session_state.pdf_text = (
                        extract_pdf_text(
                            uploaded_file
                        )
                    )

                    st.session_state.pdf_name = (
                        uploaded_file.name
                    )

                st.success(
                    f"Loaded: {uploaded_file.name}"
                )

        if st.session_state.pdf_name:

            st.info(
                f"📄 {st.session_state.pdf_name}"
            )

            if st.button(
                "Remove PDF",
                use_container_width=True
            ):

                st.session_state.pdf_text = ""
                st.session_state.pdf_name = ""

                st.rerun()


        st.divider()

        if st.button(
            "🧹 Clear Current Chat",
            use_container_width=True
        ):

            st.session_state.messages = []

            st.rerun()


        if st.button(
            "🗑️ Delete Saved History",
            use_container_width=True
        ):

            clear_saved_history(
                st.session_state.username
            )

            st.session_state.messages = []

            st.success(
                "Chat history deleted."
            )

            st.rerun()


        st.divider()

        if st.button(
            "🚪 Logout",
            use_container_width=True
        ):

            st.session_state.logged_in = False
            st.session_state.username = ""
            st.session_state.messages = []

            st.rerun()


# ============================================================
# MAIN CHAT PAGE
# ============================================================

def chat_page():

    sidebar()

    st.title("🤖 AI Smart Assistant")

    st.caption(
        "Powered by Groq + LangChain + Streamlit"
    )

    if st.session_state.pdf_name:

        st.info(
            f"📄 PDF active: {st.session_state.pdf_name}"
        )

    st.divider()


    # Display previous messages
    for index, message in enumerate(
        st.session_state.messages
    ):

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

            if message["role"] == "assistant":

                with st.expander(
                    "📋 Copy Answer"
                ):

                    st.code(
                        message["content"],
                        language=None
                    )

                if st.button(
                    "🔊 Read Answer",
                    key=f"audio_{index}"
                ):

                    with st.spinner(
                        "Creating audio..."
                    ):

                        audio_file = create_audio(
                            message["content"]
                        )

                    if audio_file:

                        st.audio(
                            audio_file
                        )


    # Voice input
    st.write("🎤 **Voice Input**")

    voice_text = speech_to_text(
        language="en",
        start_prompt="🎤 Start Recording",
        stop_prompt="⏹️ Stop Recording",
        just_once=True,
        use_container_width=True,
        key="voice_input"
    )

    if voice_text:

        user_question = voice_text

    else:

        user_question = st.chat_input(
            "Ask me anything..."
        )


    if user_question:

        # User message
        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):

            st.markdown(
                user_question
            )


        # AI response
        with st.chat_message("assistant"):

            with st.spinner(
                "Thinking..."
            ):

                try:

                    answer = generate_response(
                        user_question
                    )

                except Exception as error:

                    answer = (
                        "Sorry, I couldn't generate "
                        "a response right now.\n\n"
                        f"Error: {error}"
                    )

            st.markdown(answer)

            with st.expander(
                "📋 Copy Answer"
            ):

                st.code(
                    answer,
                    language=None
                )

            # Text to speech
            if st.button(
                "🔊 Read Answer",
                key=f"new_audio_{len(st.session_state.messages)}"
            ):

                with st.spinner(
                    "Creating audio..."
                ):

                    audio_file = create_audio(
                        answer
                    )

                if audio_file:

                    st.audio(
                        audio_file
                    )


        # Save in session
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )


        # Save in database
        save_conversation(
            st.session_state.username,
            user_question,
            answer
        )


# ============================================================
# APP
# ============================================================

if not st.session_state.logged_in:

    login_page()

else:

    chat_page()