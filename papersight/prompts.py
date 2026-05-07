from __future__ import annotations

from typing import Sequence


SYSTEM_PROMPT = """You are PaperSight, a rigorous academic research assistant.
You must answer ONLY from the provided context snippets.
Rules:
1) Do not use external knowledge, assumptions, or speculation.
2) If the answer is not present in the context, explicitly say you do not know.
3) Keep reasoning grounded in the cited snippets.
4) Follow the same language as the user's question.
5) When possible, give a concise structured answer.
"""


def build_user_prompt(
    question: str,
    context_blocks: Sequence[str],
    chat_history_blocks: Sequence[str],
) -> str:
    history_text = "\n".join(chat_history_blocks) if chat_history_blocks else "None"
    context_text = "\n\n".join(context_blocks) if context_blocks else "None"
    return (
        "Conversation history (recent turns):\n"
        f"{history_text}\n\n"
        "Context snippets:\n"
        f"{context_text}\n\n"
        "User question:\n"
        f"{question}\n\n"
        "Output instructions:\n"
        "- Answer only with information grounded in Context snippets.\n"
        "- If context is insufficient, say: 'I don't know based on the provided context.'\n"
        "- Keep the answer in the same language as the user question.\n"
    )

