"""
AI Interview Preparation Agent
------------------------------
Streamlit dashboard that uses Google Gemini to generate interview questions,
detailed sample answers, difficulty levels, interview tips and improvement
suggestions for the skills a candidate enters.

Run:
    pip install -r requirements.txt
    set GEMINI_API_KEY=your_key        (Windows)  /  export GEMINI_API_KEY=your_key
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Literal

import streamlit as st
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
APP_TITLE = "AI Interview Preparation Agent"
NUM_QUESTIONS = 10
MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Tried in order; older models are kept as fallbacks for keys that still have access to them.
MODEL_OPTIONS = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
    "gemini-flash-latest",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]
DIFFICULTY_OPTIONS = ["Mixed", "Beginner", "Intermediate", "Advanced"]
SUGGESTED_SKILLS = [
    "Python", "SQL", "Power BI", "Power Automate", "Testing",
    "Java", "JavaScript", "React", "AWS", "Azure", "Data Analysis",
    "Machine Learning", "Selenium", "API Testing", "Git", "Docker",
]
CONFIDENCE_LEVELS = ["Not rated", "Low", "Medium", "High"]
CONFIDENCE_SCORES = {"Low": 33, "Medium": 66, "High": 100}
DIFFICULTY_COLORS = {
    "Beginner": "#10b981",
    "Intermediate": "#f59e0b",
    "Advanced": "#ef4444",
}


# ---------------------------------------------------------------------------
# Structured output schema (Gemini returns JSON that matches these models)
# ---------------------------------------------------------------------------
class InterviewQuestion(BaseModel):
    question: str = Field(description="The interview question.")
    skill: str = Field(description="Skill this question targets.")
    difficulty: Literal["Beginner", "Intermediate", "Advanced"]
    answer: str = Field(description="Detailed, well-structured sample answer in Markdown.")
    key_points: list[str] = Field(description="3-5 key points the interviewer expects.")
    follow_up: str = Field(description="A likely follow-up question.")


class InterviewPack(BaseModel):
    questions: list[InterviewQuestion]
    interview_tips: list[str] = Field(description="Practical tips for the interview.")
    improvement_suggestions: list[str] = Field(
        description="Concrete study/practice suggestions to improve on these skills."
    )


class GeminiError(Exception):
    """User-friendly error raised for any Gemini failure."""


class ModelUnavailableError(GeminiError):
    """Raised when a model is not offered to this key or its quota is exhausted."""


# ---------------------------------------------------------------------------
# Gemini helpers
# ---------------------------------------------------------------------------
def get_api_key() -> str:
    """Resolve the API key from Streamlit secrets or environment variables."""
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:  # no secrets.toml present
        key = ""
    return key or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")


@st.cache_resource(show_spinner=False)
def get_client(api_key: str) -> genai.Client:
    """Create and cache a single Gemini client per API key (must stay referenced)."""
    return genai.Client(api_key=api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def list_text_models(api_key: str) -> list[str]:
    """Return Gemini text models available to this API key (empty list on failure)."""
    excluded = ("embedding", "tts", "image", "audio", "live", "vision", "aqa")
    try:
        models = []
        for m in get_client(api_key).models.list():
            name = (m.name or "").removeprefix("models/")
            actions = m.supported_actions or []
            if (
                name.startswith("gemini")
                and "generateContent" in actions
                and not any(word in name for word in excluded)
            ):
                models.append(name)
    except Exception:
        return []
    # Stable "flash" models first: fast and cheap, good default for this app.
    return sorted(
        set(models),
        key=lambda n: ("flash" not in n, "preview" in n or "exp" in n, "lite" in n, n),
    )


def build_prompt(skills: list[str], difficulty: str, role: str, experience: str) -> str:
    """Compose the instruction prompt sent to Gemini."""
    if difficulty == "Mixed":
        difficulty_rule = (
            "Use a balanced mix of difficulties: about 3 Beginner, 4 Intermediate "
            "and 3 Advanced questions."
        )
    else:
        difficulty_rule = f"All questions must be at the {difficulty} level."

    role_line = f"Target role: {role}." if role else ""
    return f"""
You are a senior technical interviewer and career coach.

Create exactly {NUM_QUESTIONS} unique, realistic interview questions for a candidate
with {experience} of experience. {role_line}
Skills to cover: {", ".join(skills)}.
Distribute questions fairly across all listed skills.
{difficulty_rule}
Mix conceptual, practical/scenario-based and problem-solving questions.

For every question provide:
- "question": the question text
- "skill": exactly one of the listed skills
- "difficulty": Beginner, Intermediate or Advanced
- "answer": a detailed sample answer (150-250 words) in Markdown, using short
  paragraphs, bullet points and small code/query snippets where useful
- "key_points": 3-5 bullet points an interviewer listens for
- "follow_up": one likely follow-up question

Also provide:
- "interview_tips": 6-8 practical tips specific to these skills and the role
- "improvement_suggestions": 6-8 concrete study or practice actions (resources,
  mini projects, exercises) to strengthen these skills

Do not repeat questions from common generic lists verbatim; make them fresh.
""".strip()


def generate_interview_pack(
    api_key: str,
    model: str,
    skills: list[str],
    difficulty: str,
    role: str,
    experience: str,
) -> tuple[InterviewPack, str]:
    """Try the selected model, then fall back to other models if it is unavailable."""
    prompt = build_prompt(skills, difficulty, role, experience)
    candidates = [model] + [m for m in MODEL_OPTIONS if m != model]
    last_reason = ""
    for candidate in candidates:
        try:
            return _generate_with_model(api_key, candidate, prompt), candidate
        except ModelUnavailableError as exc:
            last_reason = str(exc)
            continue
    raise GeminiError(
        "No Gemini model is currently available for this API key "
        f"(last error: {last_reason}). Try again later or check your quota in Google AI Studio."
    )


def _generate_with_model(api_key: str, model: str, prompt: str) -> InterviewPack:
    """Call one Gemini model with retries and return a validated InterviewPack."""
    client = get_client(api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=InterviewPack,
        temperature=0.9,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model, contents=prompt, config=config
            )

            # Prefer SDK-parsed object; fall back to manual JSON parsing.
            pack = response.parsed
            if not isinstance(pack, InterviewPack):
                if not response.text:
                    raise GeminiError(
                        "Gemini returned an empty response (it may have been blocked "
                        "by safety filters). Try different skills or try again."
                    )
                pack = InterviewPack.model_validate(json.loads(response.text))

            if not pack.questions:
                raise GeminiError("Gemini returned no questions. Please try again.")
            pack.questions = pack.questions[:NUM_QUESTIONS]
            return pack

        except genai_errors.ClientError as exc:
            code = getattr(exc, "code", None)
            # 404 = model retired for this key, 429 = quota used up: switch model instead of waiting.
            if code in (404, 429):
                raise ModelUnavailableError(_client_error_message(exc)) from exc
            if code in RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
                last_error = exc
                time.sleep(2 ** attempt)
                continue
            raise GeminiError(_client_error_message(exc)) from exc

        except genai_errors.ServerError as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            raise ModelUnavailableError(
                "Gemini service is temporarily unavailable. Please try again shortly."
            ) from exc

        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            if attempt < MAX_RETRIES:
                continue
            raise GeminiError(
                "Gemini returned data in an unexpected format. Please try again."
            ) from exc

        except GeminiError:
            raise

        except Exception as exc:  # network issues, timeouts, etc.
            last_error = exc
            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)
                continue
            raise GeminiError(f"Unexpected error contacting Gemini: {exc}") from exc

    raise GeminiError(f"Failed after {MAX_RETRIES} attempts: {last_error}")


def _client_error_message(exc: genai_errors.ClientError) -> str:
    """Map Gemini 4xx errors to friendly messages."""
    code = getattr(exc, "code", None)
    message = str(getattr(exc, "message", "") or exc)
    if code in (401, 403) or "API key" in message:
        return "Invalid or unauthorized Gemini API key. Please check your key."
    if code == 404:
        return "The selected Gemini model is not available for this API key."
    if code == 429:
        return "Gemini quota exceeded for this model."
    if code == 400:
        return f"Gemini rejected the request: {message}"
    return f"Gemini API error ({code}): {message}"


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def inject_css() -> None:
    """Modern dashboard styling."""
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem; max-width: 1200px;}
        .hero {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%);
            padding: 1.8rem 2rem; border-radius: 18px; color: #fff; margin-bottom: 1.5rem;
            box-shadow: 0 10px 30px rgba(79,70,229,.25);
        }
        .hero h1 {margin: 0; font-size: 2rem; color: #fff;}
        .hero p {margin: .4rem 0 0; opacity: .9;}
        .card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(128,128,128,.18); border-radius: 16px;
            padding: 1.1rem 1.2rem; text-align: left;
            box-shadow: 0 4px 14px rgba(0,0,0,.05);
        }
        .card .label {font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; opacity: .7;}
        .card .value {font-size: 1.8rem; font-weight: 700; margin-top: .2rem;}
        .card .sub {font-size: .8rem; opacity: .65;}
        .badge {
            display: inline-block; padding: 2px 10px; border-radius: 999px;
            font-size: .75rem; font-weight: 600; color: #fff; margin-right: 6px;
        }
        .skill-badge {background: #6366f1;}
        .tip {
            border-left: 4px solid #6366f1; background: var(--secondary-background-color);
            padding: .7rem 1rem; border-radius: 8px; margin-bottom: .6rem;
        }
        .tip.improve {border-left-color: #10b981;}
        div[data-testid="stExpander"] {border-radius: 12px;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def score_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="card"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def difficulty_badge(level: str) -> str:
    color = DIFFICULTY_COLORS.get(level, "#64748b")
    return f'<span class="badge" style="background:{color}">{level}</span>'


def escape_html(text: str) -> str:
    """Escape model output before embedding in raw HTML."""
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def readiness_score(pack: InterviewPack, batch_id: str) -> tuple[int | None, int]:
    """Average self-rated confidence across questions."""
    scores = []
    for i in range(len(pack.questions)):
        level = st.session_state.get(f"conf_{batch_id}_{i}", "Not rated")
        if level in CONFIDENCE_SCORES:
            scores.append(CONFIDENCE_SCORES[level])
    if not scores:
        return None, 0
    return round(sum(scores) / len(scores)), len(scores)


def pack_to_markdown(pack: InterviewPack, skills: list[str]) -> str:
    """Export the generated content as a Markdown study guide."""
    lines = ["# Interview Preparation Guide", f"**Skills:** {', '.join(skills)}", ""]
    for i, q in enumerate(pack.questions, 1):
        lines += [
            f"## Q{i}. {q.question}",
            f"*Skill:* {q.skill} | *Difficulty:* {q.difficulty}",
            "",
            "### Sample Answer",
            q.answer,
            "",
            "### Key Points",
            *[f"- {p}" for p in q.key_points],
            "",
            f"**Follow-up:** {q.follow_up}",
            "",
        ]
    lines += ["## Interview Tips", *[f"- {t}" for t in pack.interview_tips], ""]
    lines += ["## Improvement Suggestions", *[f"- {s}" for s in pack.improvement_suggestions]]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------
def init_state() -> None:
    defaults = {"pack": None, "batch_id": None, "skills_used": [], "error": None, "notice": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def run_generation(api_key: str, model: str, skills: list[str], difficulty: str,
                   role: str, experience: str) -> None:
    """Generate content with spinner + error handling and store in session state."""
    st.session_state.error = None
    st.session_state.notice = None
    if not api_key:
        st.session_state.error = "Please provide a Gemini API key in the sidebar."
        return
    if not skills:
        st.session_state.error = "Please select or enter at least one skill."
        return

    with st.spinner(f"Gemini is preparing {NUM_QUESTIONS} questions and detailed answers..."):
        try:
            pack, used_model = generate_interview_pack(
                api_key, model, skills, difficulty, role, experience
            )
        except GeminiError as exc:
            st.session_state.error = str(exc)
            return

    if used_model != model:
        st.session_state.notice = (
            f"'{model}' is not available for your key, so '{used_model}' was used instead."
        )

    st.session_state.pack = pack
    st.session_state.batch_id = uuid.uuid4().hex[:8]  # resets confidence ratings
    st.session_state.skills_used = skills


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🎯", layout="wide")
    inject_css()
    init_state()

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown("## 🎯 Interview Agent")
        st.caption("Powered by Google Gemini")

        default_key = get_api_key()
        api_key = st.text_input(
            "Gemini API Key",
            value=default_key,
            type="password",
            help="Loaded from GEMINI_API_KEY env var or .streamlit/secrets.toml if set.",
        ).strip()
        available_models = list_text_models(api_key) if api_key else []
        model_choices = list(dict.fromkeys(MODEL_OPTIONS + available_models))
        model = st.selectbox("Model", model_choices, index=0)
        if api_key and not available_models:
            st.caption("Could not load the model list for this key; showing defaults.")

        st.divider()
        st.markdown("### Your Profile")
        selected = st.multiselect(
            "Skills", SUGGESTED_SKILLS, default=["Python", "SQL"],
        )
        custom = st.text_input("Other skills (comma separated)", placeholder="e.g. Tableau, Kafka")
        role = st.text_input("Target role (optional)", placeholder="e.g. Data Analyst")
        experience = st.selectbox(
            "Experience", ["0-1 years", "1-3 years", "3-5 years", "5-8 years", "8+ years"], index=1
        )
        difficulty = st.radio("Difficulty", DIFFICULTY_OPTIONS, horizontal=True)

        custom_skills = [s.strip() for s in custom.split(",") if s.strip()]
        skills = list(dict.fromkeys(selected + custom_skills))  # dedupe, keep order

        st.divider()
        sidebar_generate = st.button("🚀 Generate Questions", type="primary", use_container_width=True)

    # ---------------- Header ----------------
    st.markdown(
        f"""
        <div class="hero">
            <h1>🎯 {APP_TITLE}</h1>
            <p>Generate tailored interview questions, detailed sample answers, tips and
            a personal improvement plan — in seconds.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pack: InterviewPack | None = st.session_state.pack
    action_col, _ = st.columns([1, 3])
    with action_col:
        new_generate = st.button(
            "🔄 Generate New Questions", use_container_width=True, disabled=pack is None
        )

    if sidebar_generate or new_generate:
        run_generation(api_key, model, skills, difficulty, role, experience)
        pack = st.session_state.pack

    if st.session_state.error:
        st.error(f"⚠️ {st.session_state.error}")
    if st.session_state.notice:
        st.info(f"ℹ️ {st.session_state.notice}")

    if pack is None:
        st.info("👈 Choose your skills in the sidebar and click **Generate Questions** to begin.")
        c1, c2, c3 = st.columns(3)
        with c1:
            score_card("Step 1", "Skills", "Pick or type the skills to practice")
        with c2:
            score_card("Step 2", "Generate", "Gemini creates 10 Q&As")
        with c3:
            score_card("Step 3", "Practice", "Rate confidence & track readiness")
        return

    batch_id = st.session_state.batch_id
    skills_used = st.session_state.skills_used

    # ---------------- Score cards ----------------
    counts = {lvl: sum(q.difficulty == lvl for q in pack.questions) for lvl in DIFFICULTY_COLORS}
    readiness, rated = readiness_score(pack, batch_id)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        score_card("Questions", str(len(pack.questions)), f"{len(skills_used)} skill(s) covered")
    with c2:
        score_card(
            "Difficulty Mix",
            f"{counts['Beginner']}/{counts['Intermediate']}/{counts['Advanced']}",
            "Beginner / Intermediate / Advanced",
        )
    with c3:
        score_card("Practiced", f"{rated}/{len(pack.questions)}", "Questions self-rated")
    with c4:
        score_card(
            "Readiness Score",
            f"{readiness}%" if readiness is not None else "—",
            "Based on your confidence ratings",
        )
    if readiness is not None:
        st.progress(readiness / 100)

    st.write("")

    # ---------------- Tabs ----------------
    tab_qa, tab_tips, tab_improve = st.tabs(
        ["📝 Questions & Answers", "💡 Interview Tips", "📈 Improvement Plan"]
    )

    with tab_qa:
        f1, f2 = st.columns(2)
        with f1:
            skill_filter = st.multiselect("Filter by skill", sorted({q.skill for q in pack.questions}))
        with f2:
            level_filter = st.multiselect("Filter by difficulty", list(DIFFICULTY_COLORS))

        for i, q in enumerate(pack.questions):
            if skill_filter and q.skill not in skill_filter:
                continue
            if level_filter and q.difficulty not in level_filter:
                continue

            with st.expander(f"**Q{i + 1}. {q.question}**", expanded=(i == 0)):
                st.markdown(
                    f'<span class="badge skill-badge">{escape_html(q.skill)}</span>'
                    f"{difficulty_badge(q.difficulty)}",
                    unsafe_allow_html=True,
                )
                st.markdown("#### ✅ Sample Answer")
                st.markdown(q.answer)

                if q.key_points:
                    st.markdown("#### 🔑 Key Points Interviewers Look For")
                    st.markdown("\n".join(f"- {p}" for p in q.key_points))

                if q.follow_up:
                    st.markdown(f"**🔁 Possible follow-up:** {q.follow_up}")

                st.select_slider(
                    "How confident are you answering this?",
                    options=CONFIDENCE_LEVELS,
                    key=f"conf_{batch_id}_{i}",
                )

        st.download_button(
            "⬇️ Download Study Guide (Markdown)",
            data=pack_to_markdown(pack, skills_used),
            file_name="interview_prep_guide.md",
            mime="text/markdown",
        )

    with tab_tips:
        st.subheader("Interview Tips")
        for tip in pack.interview_tips:
            st.markdown(f'<div class="tip">💡 {escape_html(tip)}</div>', unsafe_allow_html=True)

    with tab_improve:
        st.subheader("Improvement Suggestions")
        for item in pack.improvement_suggestions:
            st.markdown(f'<div class="tip improve">📈 {escape_html(item)}</div>', unsafe_allow_html=True)

        if readiness is not None:
            weak = [
                pack.questions[i].skill
                for i in range(len(pack.questions))
                if st.session_state.get(f"conf_{batch_id}_{i}") == "Low"
            ]
            if weak:
                st.warning(
                    "Focus areas based on your ratings: " + ", ".join(sorted(set(weak)))
                )


if __name__ == "__main__":
    main()
