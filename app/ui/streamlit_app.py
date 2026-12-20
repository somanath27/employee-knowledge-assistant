"""Streamlit chat UI for the Employee Knowledge Assistant."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import streamlit as st
from langchain_core.language_models import BaseChatModel

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.chat_store import Chat, ChatStore, group_by_date, matches, new_chat_id  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.ingest import format_report  # noqa: E402
from app.intents import REPLIES, small_talk_kind  # noqa: E402
from app.llm_factory import (  # noqa: E402
    PROVIDER_NAMES,
    LLMOption,
    LLMUnavailableError,
    available_llm_options,
    check_llm_ready,
    get_chat_model,
    settings_for,
    warm_up,
)
from app.logging_setup import setup_logging  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402
from app.rag_chain import QueryOptions, RAGPipeline, RAGResponse  # noqa: E402
from app.retrieval import ScoredChunk  # noqa: E402
from app.vectorstore import MANIFEST_NAME, EmptyIndexError, sync_index  # noqa: E402

logger = logging.getLogger(__name__)

APP_TITLE = "Employee Knowledge Assistant"
ASSISTANT_AVATAR = ":material/support_agent:"
USER_AVATAR = ":material/person:"
MODE_LABELS = {"hybrid": "Hybrid", "vector": "Vector only"}
SIDEBAR_TITLE_CHARS = 30
MODE_HELP = "Hybrid = meaning-based search + keyword (BM25) search, fused. Vector only = meaning-based search."
STEP_LABELS = {
    "rewrite": ":material/edit_note: Understanding your follow-up question…",
    "retrieve": ":material/manage_search: Searching the documents…",
    "rerank": ":material/sort: Reranking the most relevant passages…",
}
SAMPLE_TOPICS = [
    (
        "Leave & time off",
        ":material/beach_access:",
        ["How many days of earned leave do employees get each year?", "Can I save my unused vacation days for next year?"],
    ),
    (
        "Travel & expenses",
        ":material/flight:",
        ["What is the hotel limit in a Tier 1 city?", "Who approves an expense claim of 60,000 rupees?"],
    ),
    (
        "IT & security",
        ":material/shield:",
        ["I left my work laptop in a taxi. What should I do?", "What is PassVault used for?"],
    ),
    (
        "Benefits & conduct",
        ":material/health_and_safety:",
        [
            "What is the sum insured under the family floater health insurance?",
            "What is the maximum value of a gift I can accept?",
        ],
    ),
]

STYLE = """
<style>
header[data-testid="stHeader"] { height: 2.5rem; background: transparent; }
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem !important; }
[data-testid="stMainBlockContainer"] h1 { padding-top: 0.25rem; }
[data-testid="stSidebarHeader"] { height: 2.5rem !important; padding-top: 0.5rem !important; padding-bottom: 0 !important; }
[data-testid="stSidebarUserContent"] { padding-top: 0 !important; }

section[data-testid="stSidebar"] { background: #F8FAFC; }
[class*="st-key-chat-row-"] { flex-wrap: nowrap !important; align-items: center; }
[class*="st-key-open-"] { flex: 1 1 auto !important; min-width: 0 !important; overflow: hidden; }
[class*="st-key-open-"] button { width: 100%; min-width: 0; justify-content: flex-start; padding-left: 0.5rem; }
[class*="st-key-open-"] button div,
[class*="st-key-open-"] button p { min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left; }
[class*="st-key-delete-"] { flex: 0 0 auto !important; }
[class*="st-key-delete-"] button { opacity: 0.35; }
[class*="st-key-delete-"] button:hover { opacity: 1; }
.st-key-chat-groups [data-testid="stCaptionContainer"] { margin-top: 0.6rem; font-weight: 600; }

[class*="st-key-sample-"] button { justify-content: flex-start; text-align: left; }
[class*="st-key-sample-"] button p { text-align: left; }

[data-testid="stChatMessage"] { border-radius: 14px; padding: 0.8rem 1rem; }
[class*="st-key-user-msg-"] [data-testid="stChatMessage"] { background: #EEF2FF; }

.st-key-composer {
    border-radius: 18px !important;
    background: #FFFFFF;
    box-shadow: 0 2px 14px rgba(15, 23, 42, 0.08);
    padding: 0.35rem 0.6rem 0.5rem 0.6rem !important;
}
.st-key-composer [data-testid="stChatInput"],
.st-key-composer [data-testid="stChatInput"] > div {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}
.st-key-input-controls [data-baseweb="select"] > div {
    border: none !important;
    background: #F1F5F9 !important;
    border-radius: 999px !important;
    min-height: 2rem;
    font-size: 0.85rem;
}
.st-key-input-controls button { border-radius: 999px !important; font-size: 0.85rem; }
</style>
"""


def index_version(settings: Settings) -> str:
    """Changes whenever ingestion writes a new manifest, so caches refresh."""
    manifest = settings.vectorstore_dir / MANIFEST_NAME
    return str(manifest.stat().st_mtime_ns) if manifest.exists() else "none"


@st.cache_resource(show_spinner="Loading the document index and models (first run downloads ~250 MB)...")
def get_pipeline(version: str) -> RAGPipeline:  # noqa: ARG001
    return RAGPipeline(get_settings())


@st.cache_resource(show_spinner=False)
def get_llm(provider: str, model: str) -> BaseChatModel:
    """One chat-model object per (provider, model), shared by all sessions."""
    return get_chat_model(settings_for(get_settings(), LLMOption(provider, model)))


@st.cache_resource(show_spinner="Loading the language model into memory...")
def warm_llm(provider: str, model: str) -> bool:
    """Load the model once per process, so the first question doesn't wait for it."""
    warm_up(settings_for(get_settings(), LLMOption(provider, model)))
    return True


def read_manifest(settings: Settings) -> dict:
    path = settings.vectorstore_dir / MANIFEST_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def chat_store(settings: Settings) -> ChatStore:
    return ChatStore(settings.chat_history_dir, settings.chat_history_days)


def init_session(settings: Settings) -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("memory", ConversationMemory(settings.memory_window_turns))
    st.session_state.setdefault("chat_id", new_chat_id())
    if "chats_purged" not in st.session_state:
        chat_store(settings).purge_expired()
        st.session_state.chats_purged = True


def start_new_chat(settings: Settings) -> None:
    """A fresh, empty conversation. The current one stays in the chat history."""
    st.session_state.chat_id = new_chat_id()
    st.session_state.messages = []
    st.session_state.memory = ConversationMemory(settings.memory_window_turns)


def open_chat(settings: Settings, chat: Chat) -> None:
    """Reopen a saved chat, rebuilding its memory so follow-ups keep working."""
    st.session_state.chat_id = chat.id
    st.session_state.messages = chat.messages
    st.session_state.memory = memory_from_messages(chat.messages, settings.memory_window_turns)


def memory_from_messages(messages: list[dict], window_turns: int) -> ConversationMemory:
    """Question/answer pairs from saved messages (small talk is not remembered)."""
    memory = ConversationMemory(window_turns)
    for question, answer in zip(messages, messages[1:]):
        is_pair = question["role"] == "user" and answer["role"] == "assistant"
        if is_pair and not answer.get("details", {}).get("small_talk"):
            memory.add_turn(question["content"], answer["content"])
    return memory


def save_current_chat(settings: Settings) -> None:
    try:
        chat_store(settings).save(st.session_state.chat_id, st.session_state.messages)
    except Exception as exc:
        logger.warning("Could not save the chat: %s", exc)


def render_history_sidebar(settings: Settings) -> None:
    with st.sidebar:
        st.markdown(f"#### :material/support_agent: {APP_TITLE}")
        if st.button("New chat", icon=":material/edit_square:", type="primary", width="stretch"):
            start_new_chat(settings)
            st.rerun()

        store = chat_store(settings)
        if not store.enabled:
            st.caption("Chat history is off (CHAT_HISTORY_DAYS=0).")
            return
        query = st.text_input(
            "Search chats", placeholder="Search chats", icon=":material/search:", label_visibility="collapsed"
        )
        chats = [chat for chat in store.list_chats() if matches(chat, query)]
        if not chats:
            st.caption("No chats match your search." if query else "Your conversations will appear here.")
        with st.container(key="chat-groups", gap=None):
            for label, group in group_by_date(chats):
                st.caption(label)
                for chat in group:
                    render_chat_row(settings, store, chat)
        st.caption(f":material/history: Chats are kept on this computer for {store.retention_days} days.")


def short_title(title: str) -> str:
    return title if len(title) <= SIDEBAR_TITLE_CHARS else title[: SIDEBAR_TITLE_CHARS - 1].rstrip() + "…"


def render_chat_row(settings: Settings, store: ChatStore, chat: Chat) -> None:
    """One line: the chat title (shortened if needed) and a delete icon."""
    current = chat.id == st.session_state.chat_id
    with st.container(
        horizontal=True, wrap=False, gap="small", vertical_alignment="center", key=f"chat-row-{chat.id}"
    ):
        if st.button(
            short_title(chat.title),
            key=f"open-{chat.id}",
            type="secondary" if current else "tertiary",
            width="stretch",
            help=f"{chat.title}\n\nLast updated {chat.updated.astimezone():%d %b %Y, %H:%M}",
        ):
            open_chat(settings, chat)
            st.rerun()
        if st.button(":material/delete:", key=f"delete-{chat.id}", type="tertiary", help="Delete this chat"):
            store.delete(chat.id)
            if current:
                start_new_chat(settings)
            st.rerun()


CHAT_PLACEHOLDER = "Ask about leave, travel, IT security, benefits…"


def render_composer(settings: Settings) -> tuple[str | None, QueryOptions, LLMOption, str | None, str | None]:
    """The chat input pinned to the bottom of the page, with the settings toolbar inside it."""
    with st.bottom:
        composer = st.container(border=True, key="composer", gap="small")
    input_slot = composer.container()
    toolbar = composer.container(horizontal=True, gap="small", vertical_alignment="center", key="input-controls")

    # The toolbar is rendered first because the input is disabled when the chosen model isn't ready.
    with toolbar:
        options, llm_option = render_toolbar(settings)
    llm_issue = llm_problem(settings_for(settings, llm_option))
    problem = llm_issue or index_problem(settings)

    with input_slot:
        typed = st.chat_input(CHAT_PLACEHOLDER, key="chat_box", disabled=problem is not None)
    return typed, options, llm_option, llm_issue, problem


def render_toolbar(settings: Settings) -> tuple[QueryOptions, LLMOption]:
    """Model picker plus Search and Documents popovers."""
    defaults = QueryOptions.from_settings(settings)
    llm_option = st.selectbox(
        "Language model",
        available_llm_options(settings),
        format_func=lambda option: option.label,
        key="llm_option",
        label_visibility="collapsed",
        width=290,
        help="Ollama models you have pulled, plus Gemini / OpenAI when their API key is in .env. "
        "Switching keeps the conversation.",
    )
    with st.popover("Search", icon=":material/tune:", type="tertiary", help="How the documents are searched"):
        mode = st.segmented_control(
            "Retrieval mode",
            options=list(MODE_LABELS),
            format_func=MODE_LABELS.get,
            default=defaults.retrieval_mode,
            required=True,
            key="retrieval_mode",
            help=MODE_HELP,
        )
        rerank = st.toggle(
            "Cross-encoder reranking",
            value=defaults.rerank_enabled,
            key="rerank_enabled",
            help="Re-score the candidates with a cross-encoder and keep only the best ones.",
        )
        final_k = st.slider("Passages sent to the LLM (top-k)", 1, 10, defaults.final_k, key="final_k")
        candidate_k = st.slider(
            "Candidates before reranking",
            max(final_k, 5),
            40,
            max(defaults.candidate_k, final_k),
            key="candidate_k",
        )
    with st.popover("Documents", icon=":material/description:", type="tertiary", help="Indexed documents and re-indexing"):
        render_index_controls(settings)

    options = QueryOptions(retrieval_mode=mode, rerank_enabled=rerank, candidate_k=candidate_k, final_k=final_k)
    return options, llm_option


def render_index_controls(settings: Settings) -> None:
    manifest = read_manifest(settings)
    files = manifest.get("files", {})
    if files:
        chunks = sum(len(info["chunk_ids"]) for info in files.values())
        st.markdown(f"**{len(files)} documents** · {chunks} chunks indexed")
        st.caption(f"Updated {manifest.get('updated_at', '?')} · folder `{settings.documents_dir.name}/`")
        with st.expander("Indexed files"):
            st.markdown("\n".join(f"- {name}" for name in sorted(files)))
    else:
        st.markdown("**No documents indexed yet.**")

    rebuild = st.checkbox("Full rebuild", help="Delete the index and re-index every file.")
    if st.button("Ingest / Re-index documents", icon=":material/sync:", type="primary", width="stretch"):
        with st.status("Indexing documents...", expanded=True) as status:
            try:
                report = sync_index(settings, rebuild=rebuild)
            except FileNotFoundError as exc:
                status.update(label="Ingestion failed", state="error")
                st.error(f"{exc}. Create the folder or set DOCUMENTS_DIR in .env.")
                return
            st.code(format_report(report), language=None)
            state = "error" if report.total_chunks == 0 else "complete"
            status.update(label="Ingestion finished", state=state)
        get_pipeline.clear()


def render_header(settings: Settings, llm_option: LLMOption, options: QueryOptions, llm_ok: bool) -> None:
    st.title(APP_TITLE)
    files = read_manifest(settings).get("files", {})
    with st.container(horizontal=True, gap="small"):
        st.badge(
            f"{PROVIDER_NAMES[llm_option.provider]} · {llm_option.model}",
            icon=":material/smart_toy:",
            color="green" if llm_ok else "red",
            help="The language model writing the answers. Change it in the input box.",
        )
        if files:
            st.badge(f"{len(files)} documents", icon=":material/description:", color="blue")
        else:
            st.badge("No documents indexed", icon=":material/description:", color="orange")
        search = MODE_LABELS[options.retrieval_mode] + (" + reranking" if options.rerank_enabled else "")
        st.badge(search, icon=":material/manage_search:", color="violet")


def render_welcome() -> None:
    """Shown while the conversation is empty: what the assistant can do, with clickable examples."""
    st.markdown("### How can I help you today?")
    st.caption(
        "Ask about company policies: leave, travel, IT security, benefits and more. Answers come only from "
        "the company documents, with sources. Pick a question to start, or type your own."
    )
    columns = st.columns(2)
    for index, (topic, icon, questions) in enumerate(SAMPLE_TOPICS):
        with columns[index % 2].container(border=True):
            st.markdown(f"**{icon} {topic}**")
            for question in questions:
                if st.button(question, key=f"sample-{question}", type="tertiary"):
                    st.session_state.pending_question = question
                    st.rerun()
    st.caption(
        ":material/lightbulb: Follow-ups work: after the hotel question, try *\"And for Tier 2 cities?\"*. "
        "Ask something the documents don't cover and the assistant will say so instead of guessing."
    )


def escape_markdown(text: str) -> str:
    for char in "\\`*_[]#>|~":
        text = text.replace(char, "\\" + char)
    return text


def chunk_label(number: int, chunk: ScoredChunk) -> str:
    meta = chunk.document.metadata
    where = f"p.{meta['page']}" if meta.get("page") else meta.get("section") or ""
    scores = []
    if chunk.rerank_score is not None:
        scores.append(f"rerank {chunk.rerank_score:.2f}")
    scores.append(f"fused {chunk.fused_score:.3f}")
    if chunk.vector_score is not None:
        scores.append(f"vector {chunk.vector_score:.2f}")
    if chunk.bm25_score is not None:
        scores.append(f"bm25 {chunk.bm25_score:.1f}")
    location = f" · {where}" if where else ""
    return f"**[{number}] {meta['source']}**{location}  \n:gray[{' · '.join(scores)}]"


def response_details(response: RAGResponse, llm_option: LLMOption, seconds: float) -> dict:
    """The parts of a response we keep in session state (and in saved chats) for re-rendering."""
    return {
        "standalone": response.standalone_question if response.standalone_question != response.question else None,
        "sources": [source.label for source in response.sources],
        "gate_reason": response.gate_reason,
        "model": f"{PROVIDER_NAMES[llm_option.provider]} · {llm_option.model}",
        "seconds": round(seconds, 1),
        "context": [(chunk_label(i, c), c.document.page_content) for i, c in enumerate(response.context, 1)],
        "candidates": [
            {
                "rank": i,
                "chunk": c.chunk_id,
                "fused": round(c.fused_score, 4),
                "vector": None if c.vector_score is None else round(c.vector_score, 3),
                "bm25": None if c.bm25_score is None else round(c.bm25_score, 2),
                "rerank": None if c.rerank_score is None else round(c.rerank_score, 2),
            }
            for i, c in enumerate(response.candidates, 1)
        ],
        "timings": {k: round(v, 2) for k, v in response.timings.items()},
    }


def render_assistant_extras(details: dict) -> None:
    if details.get("small_talk"):
        if details.get("off_topic"):
            st.caption(":material/block: Outside what I can help with · no document search needed")
        else:
            st.caption(":material/bolt: Instant reply · no document search needed")
        return
    if details.get("sources"):
        with st.container(horizontal=True, gap="small", vertical_alignment="center"):
            st.caption("Sources")
            for label in details["sources"]:
                st.badge(label, icon=":material/description:", color="gray")

    footer = []
    if details.get("standalone"):
        footer.append(f":material/edit_note: Searched for *{escape_markdown(details['standalone'])}*")
    if details.get("gate_reason"):
        footer.append(f":material/block: Not sent to the LLM ({details['gate_reason']})")
    elif details.get("model"):
        footer.append(f":material/smart_toy: {details['model']}")
    footer.append(f":material/timer: {details.get('seconds', 0)} s")
    st.caption(" · ".join(footer))

    if details.get("context") or details.get("candidates"):
        with st.expander(f"How this answer was found · {len(details['context'])} passages", icon=":material/search_insights:"):
            for label, text in details["context"]:
                with st.container(border=True):
                    st.markdown(label)
                    st.caption(escape_markdown(text))
            st.markdown("**All candidates before reranking**")
            st.dataframe(details["candidates"], hide_index=True)
            st.caption("Timings (s): " + ", ".join(f"{k} {v}" for k, v in details["timings"].items()))


def render_history() -> None:
    for index, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            with st.container(key=f"user-msg-{index}"), st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
                st.markdown(message["content"])
                if message.get("details"):
                    render_assistant_extras(message["details"])


def answer_question(question: str, options: QueryOptions, llm_option: LLMOption) -> tuple[RAGResponse, float]:
    """Run the pipeline with live progress, streaming the answer into the page."""
    started = time.perf_counter()
    pipeline = get_pipeline(index_version(get_settings()))
    llm = get_llm(llm_option.provider, llm_option.model)
    memory = st.session_state.memory

    with st.status("Working on your question…", expanded=True) as status:

        def show_step(step: str) -> None:
            status.update(label=STEP_LABELS[step])
            status.write(STEP_LABELS[step])

        prepared = pipeline.prepare(question, memory, options, llm=llm, on_step=show_step)
        if prepared.standalone_question != question:
            status.write(f":material/edit_note: Searched for *{escape_markdown(prepared.standalone_question)}*")
        if prepared.gate_reason:
            status.update(label="No relevant passages found", state="complete", expanded=False)
        else:
            status.update(label=f"Found {len(prepared.context)} relevant passages", state="complete", expanded=False)

    placeholder = st.empty()
    answer = None if prepared.gate_reason else placeholder.write_stream(pipeline.stream_answer(prepared))
    response = pipeline.finalize(prepared, answer if isinstance(answer, str) else None, memory)
    placeholder.markdown(response.answer)
    return response, time.perf_counter() - started


FOLLOW_RESPONSE_SCRIPT = """
<script>
(() => {
  const question = document.querySelector(".st-key-user-msg-{index}");
  if (!question) return;

  let scroller = question.parentElement;
  while (scroller && !/(auto|scroll)/.test(getComputedStyle(scroller).overflowY)) {
    scroller = scroller.parentElement;
  }
  scroller = scroller || document.scrollingElement;

  question.scrollIntoView({behavior: "smooth", block: "start"});

  let following = true;
  const stop = () => { following = false; };
  scroller.addEventListener("wheel", (e) => { if (e.deltaY < 0) stop(); }, {passive: true});
  scroller.addEventListener("touchmove", stop, {passive: true});

  let lastHeight = scroller.scrollHeight, idleTicks = 0, ticks = 0;
  const timer = setInterval(() => {
    ticks += 1;
    const height = scroller.scrollHeight;
    if (height !== lastHeight) { lastHeight = height; idleTicks = 0; } else { idleTicks += 1; }
    if (!following || idleTicks > 150 || ticks > 900) { clearInterval(timer); return; }
    const hidden = height - (scroller.scrollTop + scroller.clientHeight);
    if (hidden > 8) {
      scroller.scrollBy({top: Math.min(hidden, 80), behavior: "smooth"});
    }
  }, 200);
})();
</script>
"""


def follow_response(index: int) -> None:
    """Scroll the new question (message `index`) into view, then follow its answer as it streams."""
    # Safe to allow JavaScript here: the script is fixed text and only an integer is inserted.
    st.html(FOLLOW_RESPONSE_SCRIPT.replace("{index}", str(int(index))), unsafe_allow_javascript=True)


def handle_question(question: str, options: QueryOptions, llm_option: LLMOption) -> None:
    settings = get_settings()
    index = len(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.container(key=f"user-msg-{index}"), st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)
    follow_response(index)

    kind = small_talk_kind(question)
    if kind:
        reply = REPLIES[kind]
        details = {"small_talk": True, "off_topic": kind == "off_topic"}
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            st.markdown(reply)
            render_assistant_extras(details)
        st.session_state.messages.append({"role": "assistant", "content": reply, "details": details})
        save_current_chat(settings)
        return

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        try:
            response, seconds = answer_question(question, options, llm_option)
        except (LLMUnavailableError, EmptyIndexError, ValueError) as exc:
            st.error(str(exc))
            st.session_state.messages.pop()
            return
        except Exception as exc:
            logger.exception("Unexpected error while answering")
            st.error(f"Something went wrong: {exc}. Details are in logs/app.log.")
            st.session_state.messages.pop()
            return
        details = response_details(response, llm_option, seconds)
        render_assistant_extras(details)
    st.session_state.messages.append({"role": "assistant", "content": response.answer, "details": details})
    save_current_chat(settings)


def llm_problem(settings: Settings) -> str | None:
    """Why the selected LLM can't be used, or None."""
    try:
        check_llm_ready(settings)
    except LLMUnavailableError as exc:
        return str(exc)
    return None


def index_problem(settings: Settings) -> str | None:
    """Why there is nothing to search yet, or None."""
    if read_manifest(settings).get("files"):
        return None
    return (
        "No documents are indexed yet. Put PDF, DOCX, TXT or MD files in "
        f"`{settings.documents_dir}`, then open **Documents** in the input box and click "
        "**Ingest / Re-index documents**."
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":material/support_agent:")
    st.html(STYLE)
    setup_logging()
    settings = get_settings()
    init_session(settings)

    render_history_sidebar(settings)
    typed, options, llm_option, llm_issue, problem = render_composer(settings)
    render_header(settings, llm_option, options, llm_ok=llm_issue is None)
    if problem:
        st.error(problem)
    else:
        get_pipeline(index_version(settings))
        warm_llm(llm_option.provider, llm_option.model)

    pending = st.session_state.pop("pending_question", None)
    if not st.session_state.messages and not pending:
        render_welcome()
    render_history()

    question = typed or pending
    if question and problem is None:
        handle_question(question, options, llm_option)


main()
