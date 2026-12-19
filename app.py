"""
Streamlit UI for the College AI Assistant - PREMIUM REDESIGNED EDITION
Modern, Minimalist, ChatGPT-like Interface

Features:
- Premium gradient design with soft colors
- Smooth animations and transitions
- Emotion-aware visual feedback
- Modern chat bubble design
- Dark mode support
- Quick action buttons
- Responsive layout
- Analytics dashboard
- Enhanced debug UI
- Typing indicator animation
"""

import logging
import threading
import streamlit as st
import time
from datetime import datetime, date, timezone
import os
import uuid
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Sync Streamlit Cloud secrets (if present) into environment variables for handlers
try:
    for _secret_key in (
        "GROQ_API_KEY",
        "GROQ_API_KEY_1",
        "GROQ_API_KEY_2",
        "GROQ_API_KEY_3",
        "GROQ_API_KEY_4",
        "GROQ_API_KEY_5",
        "GEMINI_API_KEY",
        "DAILY_QUERY_LIMIT",
        "SESSION_QUERY_LIMIT",
        "DISABLE_DB_LOGGING",
    ):
        if _secret_key in st.secrets and not os.getenv(_secret_key):
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:
    pass

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# Import our modules
from intent_model import IntentClassifier
from emotion_detector import EmotionDetector
from llm_handler import LLMHandler
from context_manager import ConversationContext
from database import ChatbotDatabase
from time_context import TimeContext
from scope_detector import ScopeDetector
from prompt_engineering import PromptEngineer
from session_greeter import SessionGreeter
from error_recovery import ErrorRecovery
from emotional_tone_detector import EmotionalToneDetector
from intent_refiner import IntentRefiner
from input_guardrails import sanitize_user_input
from utils import (
    get_time_greeting, get_time_of_day, calculate_confidence_percentage,
    is_college_domain_query, truncate_text, get_current_timestamp
)


# Process-wide daily rate limiter to protect API quota in public demos
_RATE_LIMIT_LOCK = threading.Lock()
_DAILY_USAGE = {"date": None, "count": 0}


def _get_int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def check_and_increment_demo_quota(session_state) -> tuple[bool, str]:
    """Enforce configurable per-session and process-wide daily query limits."""
    daily_limit = _get_int_env("DAILY_QUERY_LIMIT", 200)
    session_limit = _get_int_env("SESSION_QUERY_LIMIT", 30)

    session_count = session_state.get("session_query_count", 0)
    if session_count >= session_limit:
        return (
            False,
            f"Session query limit ({session_limit} messages) reached. "
            "Start a new session or run locally with your own API key.",
        )

    today = date.today().isoformat()
    with _RATE_LIMIT_LOCK:
        if _DAILY_USAGE["date"] != today:
            _DAILY_USAGE["date"] = today
            _DAILY_USAGE["count"] = 0
        if _DAILY_USAGE["count"] >= daily_limit:
            return (
                False,
                f"Daily demo quota ({daily_limit} requests) has been reached. "
                "Please try again tomorrow or run locally via Docker with your own API key.",
            )
        _DAILY_USAGE["count"] += 1

    session_state.session_query_count = session_count + 1
    return True, ""


# Page configuration
st.set_page_config(
    page_title="College AI Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/JosephJonathanFernandes/AAI_Chatbot",
        "Report a bug": "https://github.com/JosephJonathanFernandes/AAI_Chatbot/issues",
    }
)

# ============================================================================
# PREMIUM CSS STYLING - MODERN DESIGN
# ============================================================================

MODERN_CSS = """
<style>
    /* Root color variables */
    :root {
        --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        --secondary-gradient: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        --neutral-bg: #ffffff;
        --neutral-text: #1f2937;
        --light-bg: #f9fafb;
        --border-color: #e5e7eb;
    }

    /* Overall layout */
    .main {
        background: #ffffff;
    }

    * {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
    }

    /* Header Styling */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 0px;
        margin: -1rem -1rem 2rem -1rem;
        color: white;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.15);
    }

    .header-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
    }

    .header-subtitle {
        font-size: 1rem;
        font-weight: 400;
        opacity: 0.95;
        margin: 0;
    }

    /* Chat Message Containers */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        margin-bottom: 1.5rem;
    }

    .message-wrapper {
        display: flex;
        flex-direction: column;
        animation: slideInUp 0.3s ease-out;
    }

    @keyframes slideInUp {
        from {
            opacity: 0;
            transform: translateY(10px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* User Message */
    .user-message-container {
        display: flex;
        justify-content: flex-end;
        gap: 0.75rem;
    }

    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 18px;
        max-width: 70%;
        word-wrap: break-word;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
        font-size: 0.95rem;
        line-height: 1.5;
        animation: fadeInRight 0.3s ease-out;
    }

    @keyframes fadeInRight {
        from {
            opacity: 0;
            transform: translateX(10px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }

    /* Assistant Message */
    .assistant-message-container {
        display: flex;
        justify-content: flex-start;
        gap: 0.75rem;
        align-items: flex-start;
    }

    .assistant-avatar {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 1.2rem;
        flex-shrink: 0;
    }

    .assistant-message {
        background-color: #f3f4f6;
        color: #1f2937;
        padding: 1rem 1.5rem;
        border-radius: 18px;
        max-width: 70%;
        word-wrap: break-word;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        font-size: 0.95rem;
        line-height: 1.5;
        animation: fadeInLeft 0.3s ease-out;
        border: 1px solid #e5e7eb;
    }

    @keyframes fadeInLeft {
        from {
            opacity: 0;
            transform: translateX(-10px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }

    /* Typing Indicator */
    .typing-indicator {
        display: flex;
        gap: 4px;
        padding: 1rem 1.5rem;
        background-color: #f3f4f6;
        border-radius: 18px;
        width: fit-content;
    }

    .typing-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #9ca3af;
        animation: typing 1.4s infinite;
    }

    .typing-dot:nth-child(2) {
        animation-delay: 0.2s;
    }

    .typing-dot:nth-child(3) {
        animation-delay: 0.4s;
    }

    @keyframes typing {
        0%, 60%, 100% {
            transform: translateY(0);
            opacity: 0.7;
        }
        30% {
            transform: translateY(-10px);
            opacity: 1;
        }
    }

    /* Badge Styling */
    .badge-container {
        display: flex;
        gap: 0.5rem;
        margin-top: 0.5rem;
        flex-wrap: wrap;
    }

    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.35rem 0.75rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.3px;
    }

    .badge-in-scope {
        background: linear-gradient(135deg, #d1fae5 0%, #bbf7d0 100%);
        color: #065f46;
        border: 1px solid #6ee7b7;
    }

    .badge-out-of-scope {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        color: #7f1d1d;
        border: 1px solid #fca5a5;
    }

    .badge-clarifying {
        background: linear-gradient(135deg, #fef3c7 0%, #fcd34d 100%);
        color: #92400e;
        border: 1px solid #fbbf24;
    }

    /* Emotion Indicator */
    .emotion-indicator {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.85rem;
        margin-top: 0.5rem;
        padding: 0.35rem 0.75rem;
        background: #f0f9ff;
        border-radius: 8px;
        color: #0369a1;
    }

    /* Debug Panel */
    .debug-panel {
        background: linear-gradient(135deg, #fef3c7 0%, #fef08a 100%);
        border: 1px solid #fcd34d;
        border-radius: 12px;
        padding: 1rem;
        margin-top: 0.8rem;
        font-size: 0.85rem;
        color: #92400e;
        box-shadow: 0 2px 8px rgba(245, 158, 11, 0.15);
    }

    .debug-label {
        font-weight: 600;
        color: #b45309;
        margin-bottom: 0.35rem;
    }

    .debug-item {
        display: flex;
        justify-content: space-between;
        padding: 0.35rem 0;
        border-bottom: 1px solid rgba(245, 158, 11, 0.2);
    }

    .debug-item:last-child {
        border-bottom: none;
    }

    /* Sidebar Styling */
    .sidebar-section {
        background: #f9fafb;
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1.5rem;
        border: 1px solid #e5e7eb;
    }

    .sidebar-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1f2937;
        margin-bottom: 1rem;
        letter-spacing: -0.3px;
    }

    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.15);
        transition: transform 0.2s, box-shadow 0.2s;
    }

    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(102, 126, 234, 0.25);
    }

    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0.5rem 0;
    }

    .metric-label {
        font-size: 0.75rem;
        opacity: 0.9;
    }

    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.7rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25) !important;
        font-size: 0.95rem !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 16px rgba(102, 126, 234, 0.35) !important;
    }

    .stButton > button:active {
        transform: translateY(0) !important;
    }

    /* Input Area */
    .stChatInputContainer {
        background: white;
        border-top: 1px solid #e5e7eb;
        padding: 1.5rem 0;
    }

    .stChatInput {
        border: 2px solid #e5e7eb !important;
        border-radius: 12px !important;
        padding: 0.75rem 1rem !important;
        font-size: 0.95rem !important;
        transition: all 0.3s ease !important;
    }

    .stChatInput:focus {
        border-color: #667eea !important;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1) !important;
    }

    /* Welcome Card */
    .welcome-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 8px 24px rgba(102, 126, 234, 0.2);
    }

    .welcome-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }

    .welcome-subtitle {
        font-size: 1.1rem;
        opacity: 0.95;
        margin-bottom: 1.5rem;
    }

    /* Quick Action Buttons */
    .quick-actions {
        display: flex;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-bottom: 2rem;
        justify-content: center;
    }

    .quick-action-btn {
        background: #f3f4f6;
        border: 2px solid #e5e7eb;
        color: #1f2937;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        font-weight: 600;
        cursor: pointer;
        font-size: 0.95rem;
        transition: all 0.3s ease;
    }

    .quick-action-btn:hover {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-color: #667eea;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
    }

    /* Status Indicator */
    .status-indicator {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .status-online {
        background: #dcfce7;
        color: #166534;
    }

    .status-offline {
        background: #fee2e2;
        color: #991b1b;
    }

    /* Animations */
    @keyframes fadeIn {
        from {
            opacity: 0;
        }
        to {
            opacity: 1;
        }
    }

    @keyframes pulse {
        0%, 100% {
            opacity: 1;
        }
        50% {
            opacity: 0.5;
        }
    }

    .pulse {
        animation: pulse 2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
    }

    /* Confidence Indicator Badge */
    .confidence-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0.8rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-left: 0.75rem;
    }

    .confidence-high {
        background: linear-gradient(135deg, #d1fae5 0%, #bbf7d0 100%);
        color: #065f46;
        border: 1px solid #6ee7b7;
    }

    .confidence-medium {
        background: linear-gradient(135deg, #fef3c7 0%, #fcd34d 100%);
        color: #92400e;
        border: 1px solid #fbbf24;
    }

    .confidence-low {
        background: linear-gradient(135deg, #fee2e2 0%, #fecaca 100%);
        color: #7f1d1d;
        border: 1px solid #fca5a5;
    }

    /* Animated Confidence Bar */
    .confidence-bar-container {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-top: 0.75rem;
        padding: 0.75rem;
        background: #f9fafb;
        border-radius: 10px;
        font-size: 0.85rem;
    }

    .confidence-bar-wrapper {
        flex-grow: 1;
        height: 8px;
        background: #e5e7eb;
        border-radius: 4px;
        overflow: hidden;
        position: relative;
    }

    .confidence-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 4px;
        transition: width 0.5s ease-out;
        position: relative;
    }

    .confidence-bar-shimmer {
        position: absolute;
        top: 0;
        left: 0;
        bottom: 0;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        animation: shimmer 2s infinite;
    }

    @keyframes shimmer {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(100%); }
    }

    .confidence-text {
        font-weight: 600;
        min-width: 50px;
        text-align: right;
    }

    /* Emotion Indicator Badge */
    .emotion-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0.8rem;
        border-radius: 10px;
        font-size: 0.8rem;
        font-weight: 600;
        background: #f0f9ff;
        border: 1px solid #bfdbfe;
    }

    /* Processing Steps */
    .processing-steps {
        background: linear-gradient(135deg, #f3f4f6 0%, #e5e7eb 100%);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }

    .step-item {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.5rem 0;
        color: #374151;
        font-size: 0.9rem;
    }

    .step-icon {
        width: 24px;
        height: 24px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 50%;
        background: #dbeafe;
        color: #0369a1;
        font-size: 0.75rem;
        font-weight: bold;
    }

    .step-icon.active {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        animation: pulse 1s ease-in-out infinite;
    }

    .step-icon.completed {
        background: #d1fae5;
        color: #065f46;
    }

    .step-text {
        flex-grow: 1;
    }

    .step-status {
        font-size: 0.75rem;
        color: #6B7280;
    }

    /* Enhanced Loading State */
    .loading-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        padding: 1rem;
        background: linear-gradient(135deg, #f9fafb 0%, #f3f4f6 100%);
        border-radius: 12px;
        margin: 1rem 0;
    }

    .loading-text {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        font-size: 0.95rem;
        color: #374151;
        font-weight: 500;
    }

    .loading-spinner {
        width: 20px;
        height: 20px;
        border: 2px solid #667eea;
        border-top: 2px solid transparent;
        border-radius: 50%;
        animation: spin 0.8s linear infinite;
    }

    @keyframes spin {
        to { transform: rotate(360deg); }
    }

    /* Divider */
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #e5e7eb, transparent);
        margin: 2rem 0;
    }

    /* Dark Mode Support */
    @media (prefers-color-scheme: dark) {
        .assistant-message {
            background-color: #2d3748;
            color: #e2e8f0;
            border-color: #4a5568;
        }

        .metric-card {
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
        }

        .sidebar-section {
            background: #1a202c;
            border-color: #2d3748;
        }

        .debug-panel {
            background: rgba(245, 158, 11, 0.1);
            border-color: rgba(245, 158, 11, 0.3);
        }
    }

    /* Responsive Design */
    @media (max-width: 768px) {
        .user-message, .assistant-message {
            max-width: 85%;
        }

        .header-title {
            font-size: 2rem;
        }

        .metric-card {
            padding: 0.75rem;
        }

        .metric-value {
            font-size: 1.25rem;
        }
    }

    /* Loading State */
    .loading-pulse {
        animation: pulse 1.5s ease-in-out infinite;
    }

    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #f1f5f9;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb {
        background: #cbd5e1;
        border-radius: 10px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #94a3b8;
    }
</style>
"""

st.markdown(MODERN_CSS, unsafe_allow_html=True)


@st.cache_resource
def initialize_models():
    """Initialize all models (cached to avoid reloading)."""
    try:
        import warnings
        warnings.filterwarnings('ignore')
        
        intent_classifier = IntentClassifier()
        if not intent_classifier.is_trained:
            training_result = intent_classifier.train()
            if not training_result.get("success"):
                st.warning("⚠️ Intent classifier training in progress...")
        
        emotion_detector = EmotionDetector()
        llm_handler = LLMHandler()
        database = ChatbotDatabase()
        scope_detector = ScopeDetector()
        prompt_engineer = PromptEngineer()
        session_greeter = SessionGreeter()
        error_recovery = ErrorRecovery()
        tone_detector = EmotionalToneDetector()
        intent_refiner = IntentRefiner()
        
        return {
            "intent_classifier": intent_classifier,
            "emotion_detector": emotion_detector,
            "llm_handler": llm_handler,
            "database": database,
            "scope_detector": scope_detector,
            "prompt_engineer": prompt_engineer,
            "session_greeter": session_greeter,
            "error_recovery": error_recovery,
            "tone_detector": tone_detector,
            "intent_refiner": intent_refiner
        }
    except Exception as e:
        st.error(f"Error initializing models: {e}")
        return None


def get_emotion_emoji(emotion: str) -> str:
    """Get premium emoji and color for emotion type."""
    emotion_map = {
        "happy": "😊",
        "sad": "😢",
        "angry": "😠",
        "confused": "😕",
        "neutral": "😐",
        "excited": "🤩",
        "worried": "😟",
        "frustrated": "😤",
        "stressed": "😰",
        "delighted": "🥰",
        "skeptical": "🤨",
        "curious": "🤔",
        "calm": "😌",
        "confident": "💪",
        "uncertain": "🤷",
        "relieved": "😅",
        "grateful": "🙏"
    }
    return emotion_map.get(emotion.lower(), "😐")


def get_emotion_color(emotion: str) -> str:
    """Get color code for emotion for visual indicators."""
    emotion_colors = {
        "happy": "#10B981",  # Green
        "excited": "#F59E0B",  # Amber
        "delighted": "#EC4899",  # Pink
        "grateful": "#8B5CF6",  # Purple
        "calm": "#06B6D4",  # Cyan
        "relieved": "#6366F1",  # Indigo
        "confident": "#14B8A6",  # Teal
        "neutral": "#6B7280",  # Gray
        "curious": "#3B82F6",  # Blue
        "skeptical": "#F97316",  # Orange
        "uncertain": "#EF4444",  # Red
        "worried": "#DC2626",  # Darker Red
        "stressed": "#DC2626",  # Dark Red
        "sad": "#8B5CF6",  # Purple
        "frustrated": "#EF4444",  # Red
        "angry": "#DC2626",  # Dark Red
        "confused": "#F59E0B",  # Amber
    }
    return emotion_colors.get(emotion.lower(), "#6B7280")


def get_confidence_color(confidence: float) -> str:
    """Get visual indicator and color class based on confidence level."""
    if confidence >= 0.8:
        return "🟢"  # High confidence
    elif confidence >= 0.6:
        return "🟡"  # Medium confidence
    else:
        return "🔴"  # Low confidence


def get_confidence_class(confidence: float) -> str:
    """Get CSS class name for confidence level."""
    if confidence >= 0.8:
        return "confidence-high"
    elif confidence >= 0.6:
        return "confidence-medium"
    else:
        return "confidence-low"


def render_confidence_bar(confidence: float) -> str:
    """Render an animated confidence bar with percentage."""
    percentage = f"{confidence * 100:.0f}%"
    width = f"{min(confidence * 100, 100):.0f}%"
    color_dot = get_confidence_color(confidence)
    
    html = f"""
    <div class="confidence-bar-container">
        <span style="font-weight: 600; min-width: 30px;">{color_dot}</span>
        <div class="confidence-bar-wrapper">
            <div class="confidence-bar-fill" style="width: {width}%;">
                <div class="confidence-bar-shimmer"></div>
            </div>
        </div>
        <span class="confidence-text">{percentage}</span>
    </div>
    """
    return html


def render_message_badges(debug_info: dict) -> str:
    """Render enhanced badges for message with confidence and emotion."""
    badges_html = '<div class="badge-container">'
    
    # Emotion badge with color
    emotion = debug_info.get("emotion", "neutral")
    emotion_emoji = get_emotion_emoji(emotion)
    emotion_color = get_emotion_color(emotion)
    badges_html += f'<span class="emotion-badge" style="border-color: {emotion_color}; background: rgba({emotion_color.lstrip("#")}, 0.1); color: {emotion_color};">{emotion_emoji} {emotion.capitalize()}</span>'
    
    # Confidence badge
    confidence = debug_info.get("confidence", 0)
    confidence_class = get_confidence_class(confidence)
    confidence_pct = f"{confidence * 100:.0f}%"
    badges_html += f'<span class="confidence-badge {confidence_class}">📊 {confidence_pct} Confidence</span>'
    
    # Scope badge
    if debug_info.get("is_in_scope") is not None:
        if debug_info["is_in_scope"]:
            badges_html += '<span class="badge badge-in-scope">✓ In-Scope</span>'
        else:
            badges_html += '<span class="badge badge-out-of-scope">✗ Out-of-Scope</span>'
    
    # Clarification badge
    if debug_info.get("should_clarify"):
        badges_html += '<span class="badge badge-clarifying">🤔 Clarifying</span>'
    
    badges_html += '</div>'
    return badges_html


def render_debug_panel(debug_info: dict) -> str:
    """Render enhanced debug panel."""
    confidence = debug_info.get("confidence", 0)
    confidence_pct = f"{confidence * 100:.0f}%"
    emotion = debug_info.get("emotion", "neutral")
    
    html = f"""
    <div class="debug-panel">
        <div class="debug-label">🔍 Processing Details</div>
        <div class="debug-item">
            <span>Intent</span>
            <span><strong>{debug_info.get('intent', 'N/A')}</strong></span>
        </div>
        <div class="debug-item">
            <span>Confidence</span>
            <span><strong>{get_confidence_color(confidence)} {confidence_pct}</strong></span>
        </div>
        <div class="debug-item">
            <span>Emotion</span>
            <span><strong>{get_emotion_emoji(emotion)} {emotion.capitalize()}</strong></span>
        </div>
        <div class="debug-item">
            <span>Response Time</span>
            <span><strong>{debug_info.get('response_time', 0):.2f}s</strong></span>
        </div>
        <div class="debug-item">
            <span>LLM Source</span>
            <span><strong>{debug_info.get('llm_source', 'N/A')}</strong></span>
        </div>
        <div class="debug-item">
            <span>Scope Reason</span>
            <span><strong>{debug_info.get('scope_reason', 'N/A')}</strong></span>
        </div>
    </div>
    """
    return html


def render_processing_steps(steps_status: dict) -> str:
    """
    Render animated processing steps showing progress through pipeline.
    
    Args:
        steps_status: Dict with keys like 'intent', 'emotion', 'scope', 'llm' 
                     and values 'pending', 'active', 'completed'
    """
    step_definitions = [
        ("🧠", "Intent Analysis", "steps_status.get('intent', 'pending')"),
        ("❤️", "Emotion Detection", "steps_status.get('emotion', 'pending')"),
        ("🎯", "Scope Review", "steps_status.get('scope', 'pending')"),
        ("💬", "LLM Response", "steps_status.get('llm', 'pending')")
    ]
    
    html = '<div class="processing-steps">'
    for emoji, label, status_key in step_definitions:
        status = steps_status.get(label.lower().replace(' ', '_'), 'pending')
        status_class = 'completed' if status == 'completed' else ('active' if status == 'active' else '')
        status_icon = '✓' if status == 'completed' else ('⟳' if status == 'active' else '○')
        
        html += f'''
        <div class="step-item">
            <div class="step-icon {status_class}">{status_icon}</div>
            <div class="step-text">{emoji} {label}</div>
            <div class="step-status">{status}</div>
        </div>
        '''
    
    html += '</div>'
    return html


def render_loading_state(current_step: str, total_steps: int = 4) -> str:
    """Render enhanced loading state with progress indicator."""
    progress = (current_step_num := ["Intent", "Emotion", "Scope", "LLM"].index(current_step) + 1)
    
    html = f'''
    <div class="loading-container">
        <div class="loading-text">
            <div class="loading-spinner"></div>
            <span>Processing: {current_step} ({progress}/{total_steps})</span>
        </div>
        <div style="display: flex; gap: 0.5rem;">
    '''
    
    for i in range(total_steps):
        if i < progress:
            html += '<div style="flex: 1; height: 4px; background: #667eea; border-radius: 2px;"></div>'
        else:
            html += '<div style="flex: 1; height: 4px; background: #e5e7eb; border-radius: 2px;"></div>'
    
    html += '''
        </div>
    </div>
    '''
    return html
    """Get response tone prefix based on user emotion for empathetic UX."""
    tone_prefixes = {
        "sad": "💙 I understand. ",
        "angry": "😌 I appreciate your concern. ",
        "confused": "🤔 Let me clarify: ",
        "worried": "✨ Relax, here's the info: ",
        "frustrated": "😌 Let me help: ",
        "excited": "🎉 Excellent! ",
        "happy": "😊 Great! ",
    }
    return tone_prefixes.get(emotion.lower(), "")


def display_streaming_response(response_text: str, llm_handler: LLMHandler, emotion: str, confidence: float = 0.0) -> None:
    """
    Display response with word-by-word streaming for better UX with confidence indicator.
    Uses st.write_stream() for progressive rendering (Streamlit 1.23+).
    
    Args:
        response_text (str): Full response to stream
        llm_handler: LLM handler instance (for access to stream_response_tokens)
        emotion (str): User emotion for styling
        confidence (float): Confidence level for visual indicator
    """
    # Create a container for the response with confidence bar
    response_container = st.container()
    
    with response_container:
        # Display confidence bar if available
        if confidence > 0:
            st.markdown(render_confidence_bar(confidence), unsafe_allow_html=True)
        
        # Display as streaming text using Streamlit's write_stream
        try:
            # Use write_stream if available (Streamlit 1.23+)
            if hasattr(st, 'write_stream'):
                st.write_stream(llm_handler.stream_response_tokens(response_text))
            else:
                # Fallback for older Streamlit versions
                st.write(response_text)
        except Exception as e:
            # Fallback if streaming fails
            st.write(response_text)


def render_out_of_scope_handler(scope_reason: str) -> str:
    """Render attractive out-of-scope message with smart suggestions."""
    suggestions_map = {
        "personal": "• 📱 **Student Support Office** - Personal help\n• 📧 support@college.edu",
        "general_knowledge": "• 🔍 Try Google or Wikipedia\n• 📚 General knowledge resources",
        "technical": "• 💻 **IT Helpdesk** - Tech issues\n• 📞 ext. 5555 or it@college.edu",
        "unrelated": "• 🎓 I'm here for college topics\n• 💡 Ask about admissions, exams, placements, or campus life",
        "inappropriate": "• 📋 Keep it professional please\n• 🎓 Focus on campus-related questions",
    }
    
    suggestion_text = suggestions_map.get(scope_reason, suggestions_map["unrelated"])
    
    html = f"""
    <div style="
        background: linear-gradient(135deg, rgba(244, 67, 54, 0.08), rgba(244, 67, 54, 0.05));
        border-left: 4px solid #F44336;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
        color: #C62828;
    ">
        <div style="font-weight: 600; margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
            ⚠️ Outside College Scope
        </div>
        <div style="font-size: 0.9rem; opacity: 0.85; margin-bottom: 0.75rem;">
            I'm specialized in college topics. Here's where you can go instead:
        </div>
        <div style="font-size: 0.85rem; line-height: 1.7; color: #D32F2F;">
            {suggestion_text}
        </div>
    </div>
    """
    return html


def chat_interface():
    """Main enhanced chatbot interface."""
    
    # ========== Initialize Session State ==========
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    if "conversation_context" not in st.session_state:
        st.session_state.conversation_context = ConversationContext()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "show_debug" not in st.session_state:
        st.session_state.show_debug = False
    if "user_name" not in st.session_state:
        st.session_state.user_name = None
    if "greeting_shown" not in st.session_state:
        st.session_state.greeting_shown = False
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    
    # Apply dynamic dark mode CSS based on session state
    if st.session_state.dark_mode:
        DARK_MODE_CSS = """
        <style>
            /* Override light mode for dark mode */
            .main { background: #1a1a1a; }
            .stChatMessage { background: #2d2d2d !important; }
            
            .assistant-message {
                background-color: #2d2d2d !important;
                color: #e0e0e0 !important;
                border-color: #404040 !important;
            }
            
            .assistant-avatar {
                background: linear-gradient(135deg, #764ba2 0%, #667eea 100%) !important;
            }
            
            .badge-container { background: rgba(0,0,0,0.3); }
            
            .debug-panel {
                background: rgba(245, 158, 11, 0.15) !important;
                border-color: rgba(245, 158, 11, 0.4) !important;
                color: #fbbf24 !important;
            }
            
            .stChatInput {
                background-color: #2d2d2d !important;
                color: #e0e0e0 !important;
                border-color: #404040 !important;
            }
            
            .stChatInput:focus {
                background-color: #333333 !important;
            }
            
            .sidebar-section {
                background: #2d2d2d !important;
                border-color: #404040 !important;
                color: #e0e0e0 !important;
            }
            
            .sidebar-title { color: #e0e0e0 !important; }
            
            /* Keep header gradient in both modes */
            .header-container {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            }
        </style>
        """
        st.markdown(DARK_MODE_CSS, unsafe_allow_html=True)
    
    # ========== Initialize Models ==========
    models = initialize_models()
    if not models:
        st.error("Failed to initialize models.")
        return
    
    intent_classifier = models["intent_classifier"]
    emotion_detector = models["emotion_detector"]
    llm_handler = models["llm_handler"]
    database = models["database"]
    scope_detector = models["scope_detector"]
    prompt_engineer = models["prompt_engineer"]
    session_greeter = models["session_greeter"]
    error_recovery = models["error_recovery"]
    tone_detector = models["tone_detector"]
    intent_refiner = models["intent_refiner"]
    
    time_context = TimeContext()
    
    # ========== SIDEBAR ==========
    with st.sidebar:
        # Sidebar Header
        st.markdown("## ⚙️ Settings")
        
        # Toggle controls
        col1, col2 = st.columns(2)
        with col1:
            st.session_state.show_debug = st.checkbox(
                "Debug",
                value=st.session_state.show_debug,
                help="Show detailed processing info"
            )
        with col2:
            st.session_state.dark_mode = st.checkbox(
                "Dark",
                value=st.session_state.dark_mode,
                help="Toggle dark mode"
            )
        
        # Action buttons
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.messages = []
                st.session_state.conversation_context = ConversationContext()
                st.success("Chat cleared!")
                st.rerun()
        with col2:
            if st.button("🔄 Reset", use_container_width=True):
                # Reset all session state
                st.session_state.messages = []
                st.session_state.conversation_context = ConversationContext()
                st.session_state.greeting_shown = False
                st.session_state.session_id = str(datetime.now().timestamp())
                st.success("App reset to initial state!")
                st.rerun()
        
        st.divider()
        
        # Analytics Section
        st.markdown("### 📊 Analytics")
        analytics = database.get_analytics_summary()
        
        if analytics:
            # Metrics in cards
            col1, col2 = st.columns(2)
            with col1:
                total = analytics.get("total_interactions", 0)
                st.metric("Queries", total, label_visibility="collapsed")
            with col2:
                conf = analytics.get("average_confidence", 0)
                st.metric("Confidence", f"{conf:.0%}", label_visibility="collapsed")
            
            col1, col2 = st.columns(2)
            with col1:
                time_m = analytics.get("average_response_time", 0)
                st.metric("Avg Time", f"{time_m:.1f}s", label_visibility="collapsed")
            with col2:
                llm_stats = llm_handler.get_stats()
                fallback = llm_stats.get('fallback_rate', 0)
                st.metric("Fallback", f"{fallback:.0f}%", label_visibility="collapsed")
            
            # Top intents
            if analytics.get("top_intents"):
                st.markdown("**Top Intents**")
                for intent, count in list(analytics["top_intents"].items())[:3]:
                    st.caption(f"📌 {intent}: {count}")
        
        st.divider()
        
        # System Status
        st.markdown("### ℹ️ System")
        
        model_info = intent_classifier.get_model_info()
        status = "✅" if model_info["is_trained"] else "⏳"
        st.caption(f"{status} Classifier: {model_info.get('intents_count', 0)} intents")
        
        groq_status = "✅" if llm_handler.groq_api_key else "⚠️"
        st.caption(f"{groq_status} Groq API")
        
        st.caption(f"🌍 Emotion Detector: Active")
        st.caption(f"🎯 Scope Detection: Active")
        
        st.divider()
        
        # Session info
        st.markdown("### 🔑 Session")
        st.caption(f"ID: `{st.session_state.session_id}`")
        st.caption(f"Time: {get_current_timestamp()}")
    
    # ========== MAIN CONTENT ==========
    
    # Header
    st.markdown(f"""
    <div class="header-container">
        <div class="header-title">🎓 College AI Assistant</div>
        <div class="header-subtitle">Smart, Context-Aware Campus Companion</div>
    </div>
    """, unsafe_allow_html=True)
    
    # ========== WELCOME SCREEN ==========
    if not st.session_state.greeting_shown and len(st.session_state.messages) == 0:
        st.markdown("""
        <div class="welcome-card">
            <div class="welcome-title">👋 Welcome to Your Campus Assistant</div>
            <div class="welcome-subtitle">Ask me anything about fees, exams, placements, or campus life</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Name input
        col1, col2 = st.columns([0.7, 0.3])
        with col1:
            user_name = st.text_input(
                "What's your name?",
                placeholder="Enter your name (optional)...",
                key="name_input"
            )
        with col2:
            if st.button("Start", use_container_width=True, type="primary"):
                st.session_state.user_name = user_name.strip() if user_name else "there"
                st.session_state.greeting_shown = True
                st.session_state.session_start_time = time.time()
                
                session_greeter_instance = SessionGreeter(
                    user_name=st.session_state.user_name,
                    is_returning=False
                )
                greeting = session_greeter_instance.greet(include_prompt=True)
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": greeting,
                    "debug_info": {
                        "intent": "greeting",
                        "confidence": 1.0,
                        "emotion": "friendly",
                        "llm_source": "session_greeter",
                        "response_time": 0,
                        "is_in_scope": True,
                        "should_clarify": False,
                        "scope_reason": "system_greeting"
                    }
                })
                st.rerun()
        
        # Quick action suggestions
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**💡 Try asking about:**")
        
        quick_topics = [
            ("💰 Fees", "What are the admission fees?"),
            ("📅 Exams", "When are the exams scheduled?"),
            ("🎯 Placements", "Tell me about placements"),
            ("🏢 Campus", "What facilities are available?"),
        ]
        
        cols = st.columns(len(quick_topics))
        for idx, (label, query) in enumerate(quick_topics):
            if cols[idx].button(label, use_container_width=True):
                st.session_state.user_name = "there"
                st.session_state.greeting_shown = True
                session_greeter_instance = SessionGreeter(user_name="there", is_returning=False)
                greeting = session_greeter_instance.greet(include_prompt=True)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": greeting,
                    "debug_info": {
                        "intent": "greeting",
                        "confidence": 1.0,
                        "emotion": "friendly",
                        "llm_source": "session_greeter",
                        "response_time": 0,
                        "is_in_scope": True,
                        "should_clarify": False,
                        "scope_reason": "system_greeting"
                    }
                })
                st.rerun()
        
        st.stop()
    
    # ========== CHAT HISTORY ==========
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="message-wrapper">
                    <div class="user-message-container">
                        <div class="user-message">{message["content"]}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            else:
                debug = message.get("debug_info", {})
                emotion = debug.get("emotion", "neutral")
                confidence = debug.get("confidence", 0)
                is_in_scope = debug.get("is_in_scope", True)
                scope_reason = debug.get("scope_reason", "")
                
                # Assistant message with emotion-aware styling
                st.markdown(f"""
                <div class="message-wrapper">
                    <div class="assistant-message-container">
                        <div class="assistant-avatar">{get_emotion_emoji(emotion)}</div>
                        <div class="assistant-message">{message["content"]}</div>
                    </div>
                    {render_message_badges(debug)}
                </div>
                """, unsafe_allow_html=True)
                
                # Display confidence bar for real-time indicator
                if confidence > 0:
                    st.markdown(render_confidence_bar(confidence), unsafe_allow_html=True)
                
                # Out-of-scope handler with suggestions
                if not is_in_scope and scope_reason:
                    st.markdown(render_out_of_scope_handler(scope_reason), unsafe_allow_html=True)
                
                # Debug panel
                if st.session_state.show_debug and debug:
                    st.markdown(render_debug_panel(debug), unsafe_allow_html=True)
    
    # ========== INPUT AREA ==========
    st.markdown("---")
    user_input = st.chat_input(
        placeholder=f"Hi {st.session_state.user_name}! Ask about fees, exams, placements..."
    )
    
    # ========== SUGGESTION CHIPS ==========
    # Show smart suggestions based on last message or default suggestions
    if st.session_state.greeting_shown and len(st.session_state.messages) > 0:
        st.markdown(
            """
            <div style="margin-top: 1rem; margin-bottom: 0.5rem; text-align: center; color: #6B7280; font-size: 0.85rem;">
                💡 Quick Questions:
            </div>
            """,
            unsafe_allow_html=True
        )
        
        col1, col2, col3, col4 = st.columns(4)
        
        suggestions = [
            ("💰 Fees", "Tell me about tuition fees and payment options"),
            ("📝 Exams", "What's the exam schedule?"),
            ("💼 Placements", "Tell me about placements"),
            ("🏢 Campus", "What facilities are available?"),
        ]
        
        cols = [col1, col2, col3, col4]
        for idx, (label, query) in enumerate(suggestions):
            if cols[idx].button(label, use_container_width=True, key=f"suggest_{idx}"):
                st.session_state.messages.append({
                    "role": "user",
                    "content": query
                })
                st.rerun()
    
    # ========== PROCESS INPUT ==========
    # Check if there's an unprocessed user message (from quick questions button)
    last_is_user = len(st.session_state.messages) > 0 and st.session_state.messages[-1]["role"] == "user"
    should_process = bool(user_input) or last_is_user
    
    if should_process:
        # If user typed something new, sanitize and add it to messages
        if user_input:
            sanitized_msg, _ = sanitize_user_input(user_input)
            message_to_process = sanitized_msg or user_input.strip()
            st.session_state.messages.append({
                "role": "user",
                "content": message_to_process
            })
        else:
            # Use the last unprocessed user message
            message_to_process, _ = sanitize_user_input(st.session_state.messages[-1]["content"])

        allowed, limit_msg = check_and_increment_demo_quota(st.session_state)
        if not allowed:
            st.session_state.messages.append({
                "role": "assistant",
                "content": limit_msg,
                "debug_info": {
                    "intent": "rate_limited",
                    "confidence": 1.0,
                    "emotion": "neutral",
                    "llm_source": "rate_limit",
                    "response_time": 0.0,
                    "is_in_scope": True,
                    "should_clarify": False,
                },
            })
            st.rerun()
        
        # Show enhanced loading state with processing steps
        progress_placeholder = st.empty()
        
        with st.spinner("✨ Thinking..."):
            start_time = time.time()
            
            # Update: Intent Analysis
            progress_placeholder.markdown(render_loading_state("Intent", 4), unsafe_allow_html=True)
            
            # Get conversation history once for context-aware operations
            history = st.session_state.conversation_context.get_history()  # Get list of dicts
            
            # Intent classification
            intent, confidence = intent_classifier.predict(message_to_process)
            
            # Update: Emotion Detection
            progress_placeholder.markdown(render_loading_state("Emotion", 4), unsafe_allow_html=True)
            
            # Emotion detection with context awareness
            emotion_result = emotion_detector.detect_emotion(
                message_to_process,
                conversation_history=history
            )
            emotion = emotion_result.get("emotion", "neutral")
            
            # Intent refinement
            refined_intent_result = intent_refiner.refine_intent(
                predicted_intent=intent,
                confidence=confidence,
                user_input=message_to_process,
                conversation_history=history,
                emotion=emotion
            )
            intent = refined_intent_result["intent"]
            confidence = refined_intent_result["confidence"]
            was_refined = refined_intent_result["refined"]
            
            # Tone detection
            tone_result = tone_detector.detect_tone(message_to_process, emotion, intent)
            emotional_tone = tone_result.get("tone_name", "informative") if isinstance(tone_result, dict) else "informative"
            tone_guidelines = tone_detector.get_response_guidelines(tone_result) if isinstance(tone_result, dict) else {}
            
            # Ensure tone_guidelines is a dict
            if not isinstance(tone_guidelines, dict):
                tone_guidelines = {}
            
            # Update: Scope Review
            progress_placeholder.markdown(render_loading_state("Scope", 4), unsafe_allow_html=True)
            
            # Scope detection (with context-aware analysis)
            # Extract just the query text from history for context awareness
            history_queries = [msg.get("content", "") for msg in history if msg.get("role") == "user"]
            scope_info = scope_detector.get_scope_info(
                message_to_process, 
                intent, 
                confidence,
                conversation_history=history_queries
            )
            is_in_scope = scope_info["is_in_scope"]
            scope_reason = scope_info["reason"]
            
            # Error recovery - use dynamic threshold check
            # IMPROVED: Don't override detected emotion; let emotion detection handle it naturally
            low_confidence_detected = False
            if confidence < 0.50:  # Increased minimum threshold
                error_info = error_recovery.handle_confidence_error(confidence, intent)
                if not error_info.get("should_proceed", True):
                    low_confidence_detected = True
                    # Don't force "confused" - let the LLM handle ambiguity gracefully
                    # The emotion was already detected in context above
            
            # Update: LLM Response Generation
            progress_placeholder.markdown(render_loading_state("LLM", 4), unsafe_allow_html=True)
            
            # Generate response
            try:
                llm_result = llm_handler.generate_response(
                    user_input=message_to_process,
                    intent=intent,
                    confidence=confidence,
                    emotion=emotion,
                    conversation_history=history,
                    tone_guidelines=tone_guidelines,
                    low_confidence_detected=low_confidence_detected
                )
                
                response = llm_result["response"]
                llm_source = llm_result.get("source", "unknown")
                response_time = llm_result.get("time", 0.0)
                should_clarify = llm_result.get("should_clarify", False)
                is_in_scope_llm = llm_result.get("is_in_scope", True)
            
            except Exception as e:
                error_recovery_result = error_recovery.handle_api_error(
                    error=e,
                    operation="llm_response_generation",
                    context={"intent": intent, "user_input": message_to_process[:50]}
                )
                # Ensure error_recovery_result is a dict before calling .get()
                if not isinstance(error_recovery_result, dict):
                    error_recovery_result = {"message": "Let me reconsider that. Could you rephrase?"}
                response = error_recovery_result.get("message", "Let me reconsider that. Could you rephrase?")
                llm_source = "fallback"
                response_time = 0.0
                should_clarify = True
                is_in_scope_llm = True
            
            total_time = time.time() - start_time
        
        # Clear loading indicator
        progress_placeholder.empty()
        
        # Add assistant response
        debug_info = {
            "intent": intent,
            "confidence": confidence,
            "emotion": emotion,
            "emotional_tone": emotional_tone,
            "intent_refined": was_refined,
            "tone_emphasis": tone_guidelines.get("emphasis"),
            "llm_source": llm_source,
            "response_time": response_time,
            "total_processing_time": f"{total_time:.2f}s",
            "is_in_scope": is_in_scope_llm,
            "should_clarify": should_clarify,
            "scope_reason": scope_reason,
            "entities": {}
        }
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "debug_info": debug_info
        })
        
        # Update context
        st.session_state.conversation_context.add_turn(
            message_to_process,
            response,
            intent,
            confidence,
            emotion
        )
        
        # Log to database
        database.log_interaction(
            user_input=message_to_process,
            intent=intent,
            confidence=confidence,
            emotion=emotion,
            response=response,
            response_time=response_time,
            llm_source=llm_source,
            is_in_scope=is_in_scope_llm,
            should_clarify=should_clarify,
            scope_reason=scope_reason,
            session_id=st.session_state.session_id
        )
        
        st.rerun()


def main():
    """Main function."""
    try:
        chat_interface()
    except Exception as e:
        st.error(f"⚠️ An error occurred: {e}")


if __name__ == "__main__":
    main()
