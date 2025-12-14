from langchain_core.messages import HumanMessage, RemoveMessage
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception,
)
import time
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from tradingagents.dataflows.config import get_config


_CODE_FENCE_RE = re.compile(r"^\s*```")


def _estimate_tokens_from_chars(text: str, chars_per_token: float) -> int:
    if chars_per_token <= 0:
        return max(1, len(text))
    return max(1, int(len(text) / chars_per_token))


def _compact_markdown_table_line(line: str) -> str:
    # Heuristic: treat as a markdown table row if it contains at least 2 pipes.
    if line.count("|") < 2:
        return line.rstrip()

    stripped = line.strip()
    has_leading = stripped.startswith("|")
    has_trailing = stripped.endswith("|")

    inner = stripped.strip("|")
    parts = [p.strip() for p in inner.split("|")]
    compact = " | ".join(parts)

    if has_leading:
        compact = "| " + compact
    if has_trailing:
        compact = compact + " |"

    return compact


def _normalize_text(
    text: str,
    *,
    strip_outer: bool = True,
    compact_markdown_tables: bool = False,
) -> str:
    if not isinstance(text, str) or not text:
        return text

    # Normalize newlines first.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    out_lines: List[str] = []
    in_code_block = False
    for raw_line in text.split("\n"):
        if _CODE_FENCE_RE.match(raw_line):
            in_code_block = not in_code_block
            out_lines.append(raw_line.rstrip())
            continue

        if in_code_block:
            out_lines.append(raw_line)
            continue

        line = raw_line.rstrip()
        if compact_markdown_tables and "|" in line:
            line = _compact_markdown_table_line(line)
        out_lines.append(line)

    normalized = "\n".join(out_lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip() if strip_outer else normalized


def _truncate_text(
    text: str,
    *,
    max_chars: int,
    head_chars: int,
    tail_chars: int,
    label: str,
) -> str:
    if not isinstance(text, str) or max_chars <= 0 or len(text) <= max_chars:
        return text

    head_chars = max(0, min(head_chars, max_chars))
    tail_chars = max(0, min(tail_chars, max_chars - head_chars))

    marker = f"\n\n[TRUNCATED {label}: {len(text)} chars → {max_chars} chars]\n\n"
    remaining = max_chars - len(marker)
    if remaining <= 0:
        # Worst case: return a minimal marker.
        return marker.strip()

    # Re-split budget between head/tail, keeping a bias to the tail by default.
    head = min(head_chars, remaining)
    tail = min(tail_chars, remaining - head)
    if head + tail < remaining:
        tail = min(len(text) - head, remaining - head)

    return text[:head] + marker + text[-tail:]


def _get_llm_runtime_config() -> Dict[str, Any]:
    cfg = get_config()
    runtime_cfg = cfg.get("llm_runtime", {}) if isinstance(cfg, dict) else {}
    if not isinstance(runtime_cfg, dict):
        runtime_cfg = {}
    return {**runtime_cfg}


def _sanitize_prompt_or_messages(prompt_or_messages: Any) -> Any:
    """
    Best-effort trimming/minification to reduce prompt bloat (esp. tool outputs / padded tables).
    This intentionally uses char-based heuristics (no tokenizer dependency).
    """
    cfg = _get_llm_runtime_config()

    chars_per_token = float(cfg.get("chars_per_token_estimate", 2.5))
    max_input_tokens = cfg.get("max_input_tokens_estimate", None)
    max_input_chars = cfg.get("max_input_chars", None)
    max_message_chars = int(cfg.get("max_message_chars", 120_000))
    max_tool_output_chars = int(cfg.get("max_tool_output_chars", 50_000))
    warn_on_input_truncation = bool(cfg.get("warn_on_input_truncation", True))

    def normalize_for_input(text: str) -> str:
        return _normalize_text(text, strip_outer=True, compact_markdown_tables=False)

    def truncate_for_role(text: str, role: Optional[str]) -> str:
        if not text:
            return text
        role_l = (role or "").lower()
        limit = max_tool_output_chars if role_l in {"tool", "function"} else max_message_chars
        if len(text) <= limit:
            return text
        return _truncate_text(
            text,
            max_chars=limit,
            head_chars=max(2_000, int(limit * 0.15)),
            tail_chars=max(2_000, int(limit * 0.85)),
            label=f"{role_l or 'message'}",
        )

    def estimate_total_tokens_from_messages(messages: Sequence[Any]) -> int:
        total_chars = 0
        for m in messages:
            content = _extract_message_content(m)
            if isinstance(content, str):
                total_chars += len(content)
        if chars_per_token <= 0:
            return max(1, total_chars)
        return max(1, int(total_chars / chars_per_token))

    # Strings (common for many agent prompts)
    if isinstance(prompt_or_messages, str):
        normalized = normalize_for_input(prompt_or_messages)

        if isinstance(max_input_chars, int) and max_input_chars > 0 and len(normalized) > max_input_chars:
            print(f"WARN: LLM input prompt too large ({len(normalized)} chars); truncating to {max_input_chars} chars.")
            normalized = _truncate_text(
                normalized,
                max_chars=max_input_chars,
                head_chars=max(2_000, int(max_input_chars * 0.2)),
                tail_chars=max(2_000, int(max_input_chars * 0.8)),
                label="prompt",
            )

        if isinstance(max_input_tokens, int) and max_input_tokens > 0:
            est_tokens = _estimate_tokens_from_chars(normalized, chars_per_token)
            if est_tokens > max_input_tokens:
                target_chars = int(max_input_tokens * chars_per_token)
                print(
                    "WARN: LLM input prompt too large "
                    f"(~{est_tokens} tokens est); truncating to ~{max_input_tokens} tokens "
                    f"(~{target_chars} chars)."
                )
                normalized = _truncate_text(
                    normalized,
                    max_chars=target_chars,
                    head_chars=max(2_000, int(target_chars * 0.2)),
                    tail_chars=max(2_000, int(target_chars * 0.8)),
                    label="prompt",
                )

        return normalized

    # Lists/tuples of messages (LangChain supports a few formats)
    if isinstance(prompt_or_messages, (list, tuple)):
        messages_in: List[Any] = list(prompt_or_messages)

        sanitized: List[Any] = []
        trunc_events: List[Tuple[str, int, int]] = []
        for msg in messages_in:
            role = _extract_message_role(msg)
            content = _extract_message_content(msg)
            if isinstance(content, str):
                normalized_content = normalize_for_input(content)
                role_l = (role or "").lower()
                limit = (
                    max_tool_output_chars if role_l in {"tool", "function"} else max_message_chars
                )
                was_truncated = len(normalized_content) > limit
                new_content = truncate_for_role(normalized_content, role)
                if new_content != content:
                    msg = _with_updated_message_content(msg, new_content)
                if was_truncated:
                    trunc_events.append((role_l or "message", len(normalized_content), len(new_content)))
            sanitized.append(msg)

        if warn_on_input_truncation and trunc_events:
            tool_truncs = sum(1 for role, _, _ in trunc_events if role in {"tool", "function"})
            other_truncs = len(trunc_events) - tool_truncs
            before_total = sum(b for _, b, _ in trunc_events)
            after_total = sum(a for _, _, a in trunc_events)
            print(
                "WARN: Truncated oversized LLM inputs "
                f"({tool_truncs} tool, {other_truncs} other); "
                f"{before_total} chars → {after_total} chars."
            )

        # Enforce a total size budget if configured (by chars and/or token estimate).
        if isinstance(max_input_chars, int) and max_input_chars > 0:
            total_chars = sum(len(_extract_message_content(m)) for m in sanitized if isinstance(_extract_message_content(m), str))
            if total_chars > max_input_chars:
                print(
                    f"WARN: LLM message input too large ({total_chars} chars); "
                    f"aggressively shrinking older messages to fit {max_input_chars} chars."
                )
                sanitized = _shrink_messages_to_char_budget(
                    sanitized,
                    char_budget=max_input_chars,
                    per_message_floor=1_000,
                )

        if isinstance(max_input_tokens, int) and max_input_tokens > 0:
            est_tokens = estimate_total_tokens_from_messages(sanitized)
            if est_tokens > max_input_tokens:
                print(
                    f"WARN: LLM message input too large (~{est_tokens} tokens est); "
                    f"aggressively shrinking older messages to ~{max_input_tokens} tokens."
                )
                char_budget = int(max_input_tokens * chars_per_token)
                sanitized = _shrink_messages_to_char_budget(
                    sanitized,
                    char_budget=char_budget,
                    per_message_floor=1_000,
                )

        return sanitized

    # Unknown input type; return as-is.
    return prompt_or_messages


def _extract_message_role(message: Any) -> Optional[str]:
    if isinstance(message, tuple) and len(message) == 2:
        role = message[0]
        return str(role) if role is not None else None
    if isinstance(message, dict):
        role = message.get("role") or message.get("type")
        return str(role) if role is not None else None
    # LangChain BaseMessage-like
    role = getattr(message, "type", None) or getattr(message, "role", None)
    return str(role) if role is not None else None


def _extract_message_content(message: Any) -> Any:
    if isinstance(message, tuple) and len(message) == 2:
        return message[1]
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", None)


def _with_updated_message_content(message: Any, new_content: str) -> Any:
    if isinstance(message, tuple) and len(message) == 2:
        return (message[0], new_content)
    if isinstance(message, dict):
        updated = dict(message)
        updated["content"] = new_content
        return updated

    # Pydantic v2
    if hasattr(message, "model_copy"):
        try:
            return message.model_copy(update={"content": new_content})
        except Exception:
            pass
    # Pydantic v1
    if hasattr(message, "copy"):
        try:
            return message.copy(update={"content": new_content})
        except Exception:
            pass
    # Fallback: try in-place mutation.
    try:
        message.content = new_content
    except Exception:
        return message
    return message


def _shrink_messages_to_char_budget(
    messages: List[Any],
    *,
    char_budget: int,
    per_message_floor: int,
) -> List[Any]:
    if char_budget <= 0:
        return messages

    # Preserve all system messages and the last message; shrink older, non-system messages first.
    system_idxs = [i for i, m in enumerate(messages) if (_extract_message_role(m) or "").lower() == "system"]
    protected_idxs = set(system_idxs)
    if messages:
        protected_idxs.add(len(messages) - 1)

    # Compute current size.
    def total_chars(msgs: List[Any]) -> int:
        total = 0
        for m in msgs:
            c = _extract_message_content(m)
            if isinstance(c, str):
                total += len(c)
        return total

    current = total_chars(messages)
    if current <= char_budget:
        return messages

    shrunk = list(messages)
    for idx, msg in enumerate(shrunk):
        if idx in protected_idxs:
            continue
        content = _extract_message_content(msg)
        if not isinstance(content, str) or len(content) <= per_message_floor:
            continue

        new_content = _truncate_text(
            content,
            max_chars=per_message_floor,
            head_chars=max(400, int(per_message_floor * 0.2)),
            tail_chars=max(400, int(per_message_floor * 0.8)),
            label=f"{(_extract_message_role(msg) or 'message').lower()}",
        )
        shrunk[idx] = _with_updated_message_content(msg, new_content)

        current = total_chars(shrunk)
        if current <= char_budget:
            break

    return shrunk


def _postprocess_llm_result(result: Any) -> Any:
    cfg = _get_llm_runtime_config()
    compact_tables = bool(cfg.get("compact_markdown_tables", True))
    max_output_chars = cfg.get("max_output_chars", None)

    content = getattr(result, "content", None)
    if not isinstance(content, str):
        return result

    normalized = _normalize_text(
        content,
        strip_outer=True,
        compact_markdown_tables=compact_tables,
    )

    if isinstance(max_output_chars, int) and max_output_chars > 0 and len(normalized) > max_output_chars:
        normalized = _truncate_text(
            normalized,
            max_chars=max_output_chars,
            head_chars=max(2_000, int(max_output_chars * 0.2)),
            tail_chars=max(2_000, int(max_output_chars * 0.8)),
            label="output",
        )

    if normalized == content:
        return result

    return _with_updated_message_content(result, normalized)


def _warn_if_likely_truncated(result: Any) -> None:
    cfg = _get_llm_runtime_config()
    if not bool(cfg.get("warn_on_output_truncation", True)):
        return

    metadata = getattr(result, "response_metadata", None)
    if not isinstance(metadata, dict):
        return

    finish_reason = (
        metadata.get("finish_reason")
        or metadata.get("finishReason")
        or metadata.get("stop_reason")
        or metadata.get("stopReason")
    )
    if not finish_reason:
        return

    fr = str(finish_reason).lower()
    if fr in {"length", "max_tokens", "max_output_tokens", "token_limit"} or "max" in fr and "token" in fr:
        print(
            "WARN: LLM output may be truncated by a token limit "
            f"(finish_reason={finish_reason}). Consider reducing prompt size or increasing `max_output_tokens`."
        )


def is_rate_limit_error(exception):
    """Check if exception is a rate limit error (429 / ResourceExhausted)."""
    error_str = str(exception).lower()
    return any(indicator in error_str for indicator in [
        "429",
        "rate limit",
        "rate_limit",
        "resourceexhausted",
        "resource exhausted",
        "quota exceeded",
        "too many requests",
    ])


@retry(
    retry=retry_if_exception(is_rate_limit_error),
    wait=wait_exponential(multiplier=2, min=16, max=60),  # 16s → 32s → 60s
    stop=stop_after_attempt(4),  # Try up to 4 times (initial + 3 retries)
    before_sleep=lambda retry_state: print(
        f"Rate limit hit. Retrying in {retry_state.next_action.sleep} seconds... "
        f"(attempt {retry_state.attempt_number}/4)"
    ),
)
def invoke_llm_with_retry(llm, prompt_or_messages):
    """
    Invoke LLM with retry logic for rate limit errors.

    Args:
        llm: The LLM instance (ChatOpenAI, ChatGoogleGenerativeAI, etc.)
        prompt_or_messages: Either a string prompt or list of messages

    Returns:
        The LLM response
    """
    sanitized = _sanitize_prompt_or_messages(prompt_or_messages)
    result = llm.invoke(sanitized)
    result = _postprocess_llm_result(result)
    _warn_if_likely_truncated(result)
    return result


@retry(
    retry=retry_if_exception(is_rate_limit_error),
    wait=wait_exponential(multiplier=2, min=16, max=60),
    stop=stop_after_attempt(4),
    before_sleep=lambda retry_state: print(
        f"Rate limit hit. Retrying in {retry_state.next_action.sleep} seconds... "
        f"(attempt {retry_state.attempt_number}/4)"
    ),
)
def invoke_chain_with_retry(chain, input_data):
    """
    Invoke a LangChain chain with retry logic for rate limit errors.

    Args:
        chain: The chain to invoke
        input_data: Input data for the chain

    Returns:
        The chain response
    """
    sanitized = _sanitize_prompt_or_messages(input_data)
    result = chain.invoke(sanitized)
    result = _postprocess_llm_result(result)
    _warn_if_likely_truncated(result)
    return result


# Import tools from separate utility files
from tradingagents.agents.utils.core_stock_tools import (
    get_stock_data
)
from tradingagents.agents.utils.technical_indicators_tools import (
    get_indicators
)
from tradingagents.agents.utils.fundamental_data_tools import (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement
)
from tradingagents.agents.utils.news_data_tools import (
    get_news,
    get_insider_sentiment,
    get_insider_transactions,
    get_global_news
)

def create_msg_delete():
    def delete_messages(state):
        """Clear messages and add placeholder for Anthropic compatibility"""
        messages = state["messages"]
        
        # Remove all messages
        removal_operations = [RemoveMessage(id=m.id) for m in messages]
        
        # Add a minimal placeholder message
        placeholder = HumanMessage(content="Continue")
        
        return {"messages": removal_operations + [placeholder]}
    
    return delete_messages


        
