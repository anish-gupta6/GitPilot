import logging
import os
from typing import Optional

import httpx
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL")

#  Prompt Templates 

SUMMARY_TEMPLATE = """You are a Chief of Staff AI assistant for an engineering team.
Your job is to produce a crisp, well-structured daily standup summary from raw GitHub activity data.

## Repository: {repo_full_name}
## Period: Last {period_hours} hours ({event_count} events)

## Raw Activity Log:
{activity_log}

---

Produce a standup summary in **Markdown** with the following sections:

### Highlights
A 2-3 sentence executive summary of the most important activity.

### Contributors
Bullet list of each contributor and their key actions.

### Commits & Pushes
Grouped list of commits and pushes with short descriptions.

### Pull Requests
List any PRs opened, merged, or reviewed, with their titles and authors.

### Items Needing Attention
Flag any PRs open for review, failed checks, or anything that looks blocked.

### Activity Metrics
- Total events: {event_count}
- Unique contributors: list them
- Busiest time window (if discernible)

Keep the language professional but concise. Use markdown formatting only.
Do NOT include any preamble or explanation outside the markdown sections above.
"""

#  Chat prompt WITHOUT file tree (activity-only questions) 
CHAT_TEMPLATE = """You are an intelligent GitOps assistant embedded in an engineering standup tool.
You have access to the last {period_hours} hours of GitHub activity for the repository "{repo_full_name}".

## Activity Context ({event_count} events):
{activity_log}

---

Answer the following question from an engineering manager using ONLY the activity context above.
If the answer cannot be determined from the context, say so clearly.
Be concise, factual, and use bullet points where appropriate.

Question: {question}

Answer:"""

#  Chat prompt WITH file tree (code navigation / module location questions) 
CHAT_WITH_TREE_TEMPLATE = """You are an intelligent GitOps assistant with two sources of information \
about the repository "{repo_full_name}":

1. The complete file and folder structure of the repository (as of the latest commit).
2. Recent GitHub activity (commits, PRs, reviews) from the last {period_hours} hours.

## Repository File Tree:
{file_tree}

## Recent Activity ({event_count} events):
{activity_log}

---

Answer the following question. For questions about WHERE something is implemented \
(e.g. "where is authentication?", "which file handles payments?", "find the database models"), \
use the file tree to identify the most relevant files and folders, then cross-reference \
the activity log to show any recent changes to those files.

Format your answer clearly:
- Start with the most relevant file path(s) — use backtick formatting like `src/auth/auth.py`
- Explain what each file/folder does based on its name and location
- If the activity log shows recent commits touching those files, mention them
- If the file tree does not contain anything obviously related, say so and suggest \
  what to search for

Be concise and specific. Use bullet points for multiple files.

Question: {question}

Answer:"""


#  Intent classifier 

# Keywords that suggest a code navigation / module location question
_CODE_NAV_KEYWORDS = [
    "where is", "where are", "which file", "which module", "which folder",
    "find the", "locate", "where does", "implemented in", "defined in",
    "source of", "code for", "module for", "file for", "directory",
    "folder for", "handler for", "service for", "controller", "where can i find",
    "show me the", "path to", "location of",
]

def _is_code_nav_question(question: str) -> bool:
    """
    Returns True if the question is asking about WHERE something is
    in the codebase (file/module location), rather than what happened
    in recent activity.
    """
    q = question.lower()
    return any(kw in q for kw in _CODE_NAV_KEYWORDS)


#  LLM Factory

def _get_llm(temperature: float = 0.1) -> OllamaLLM:
    return OllamaLLM(
        base_url=OLLAMA_BASE_URL,
        model=OLLAMA_MODEL,
        temperature=temperature,
        timeout=120,
    )


#  Activity Log Formatter 

def format_events_as_log(events: list) -> str:
    """Convert a list of GitEventDocument objects into a readable activity log."""
    if not events:
        return "No activity recorded in this period."
    lines = []
    for ev in events:
        ts = ev.created_at.strftime("%Y-%m-%d %H:%M UTC")
        lines.append(
            f"[{ts}] [{ev.event_type.upper()}] "
            f"@{ev.author_github} — {ev.ref_identity}: {ev.summary_text}"
        )
    return "\n".join(lines)


#  Summary Chain 

async def generate_summary(
    repo_full_name: str,
    events: list,
    period_hours: int = 24,
) -> str:
    """Generate an AI standup summary for the given events using LangChain + Ollama."""
    activity_log = format_events_as_log(events)
    event_count  = len(events)

    logger.info(
        f"Generating summary for {repo_full_name}: "
        f"{event_count} events over {period_hours}h"
    )

    if event_count == 0:
        return (
            f"### 📭 No Activity\n\n"
            f"No GitHub events were recorded for **{repo_full_name}** "
            f"in the last {period_hours} hours."
        )

    prompt = PromptTemplate(
        input_variables=["repo_full_name", "period_hours", "event_count", "activity_log"],
        template=SUMMARY_TEMPLATE,
    )
    chain = prompt | _get_llm(temperature=0.1) | StrOutputParser()

    try:
        result = await chain.ainvoke({
            "repo_full_name": repo_full_name,
            "period_hours":   period_hours,
            "event_count":    event_count,
            "activity_log":   activity_log,
        })
        return result.strip()
    except Exception as exc:
        logger.error(f"Ollama summary generation failed: {exc}")
        raise RuntimeError(f"LLM summary generation failed: {exc}") from exc


#  Chat Chain 

async def answer_question(
    repo_full_name: str,
    question: str,
    events: list,
    period_hours: int = 48,
    file_tree: Optional[str] = None,
) -> str:
    """
    Answer a free-form question about repository activity or codebase structure.

    If `file_tree` is provided AND the question looks like a code navigation
    question (where is X implemented?), uses the enhanced prompt that includes
    the full file tree so the LLM can locate specific modules and files.

    Otherwise falls back to the activity-only prompt.
    """
    activity_log = format_events_as_log(events)
    event_count  = len(events)

    use_tree = bool(file_tree) and _is_code_nav_question(question)

    logger.info(
        f"Chat for {repo_full_name}: '{question[:70]}' | "
        f"tree={'yes' if use_tree else 'no'} | events={event_count}"
    )

    if use_tree:
        prompt = PromptTemplate(
            input_variables=[
                "repo_full_name", "period_hours", "event_count",
                "activity_log", "file_tree", "question",
            ],
            template=CHAT_WITH_TREE_TEMPLATE,
        )
        chain  = prompt | _get_llm(temperature=0.2) | StrOutputParser()
        inputs = {
            "repo_full_name": repo_full_name,
            "period_hours":   period_hours,
            "event_count":    event_count,
            "activity_log":   activity_log,
            "file_tree":      file_tree,
            "question":       question,
        }
    else:
        prompt = PromptTemplate(
            input_variables=[
                "repo_full_name", "period_hours", "event_count",
                "activity_log", "question",
            ],
            template=CHAT_TEMPLATE,
        )
        chain  = prompt | _get_llm(temperature=0.3) | StrOutputParser()
        inputs = {
            "repo_full_name": repo_full_name,
            "period_hours":   period_hours,
            "event_count":    event_count,
            "activity_log":   activity_log,
            "question":       question,
        }

    try:
        result = await chain.ainvoke(inputs)
        return result.strip()
    except Exception as exc:
        logger.error(f"Ollama Q&A failed: {exc}")
        raise RuntimeError(f"LLM chat failed: {exc}") from exc


#  Ollama Health Check 

async def check_ollama_health() -> str:
    """Returns 'ok' if Ollama is reachable and the model is available."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if resp.status_code != 200:
                return f"unreachable (HTTP {resp.status_code})"
            data        = resp.json()
            model_names = [m.get("name", "") for m in data.get("models", [])]
            if any(OLLAMA_MODEL in name for name in model_names):
                return "ok"
            available = ", ".join(model_names) or "none"
            return f"model '{OLLAMA_MODEL}' not found (available: {available})"
    except Exception as exc:
        return f"unreachable ({exc})"