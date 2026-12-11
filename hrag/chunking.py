from dataclasses import dataclass
import re

from hrag.policies import PolicyDocument


@dataclass
class PolicyChunk:
    chunk_id: str
    doc_id: str
    policy_name: str
    category: str
    version: str
    effective_date: str
    is_active: bool
    section: str
    text: str
    token_count: int


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_policies(
    policies: list[PolicyDocument],
    chunk_size: int = 256,
    chunk_overlap: int = 50,
    active_only: bool = True,
) -> list[PolicyChunk]:
    """
    Structure-aware token chunking: preserves policy & section boundaries first,
    then splits long sections using sliding windows of `chunk_size` word-tokens
    with `chunk_overlap` overlap.
    """
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: list[PolicyChunk] = []
    for policy in policies:
        if active_only and not policy.is_active:
            continue
        for sec_idx, sec in enumerate(policy.sections, start=1):
            section_title = sec["section"]
            header_prefix = f"[{policy.doc_id} | {policy.policy_name} | {section_title} | {policy.version}] "
            body = _normalize_whitespace(sec["text"])
            tokens = body.split()

            if len(tokens) <= chunk_size:
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{policy.doc_id}-S{sec_idx}-C1",
                        doc_id=policy.doc_id,
                        policy_name=policy.policy_name,
                        category=policy.category,
                        version=policy.version,
                        effective_date=policy.effective_date,
                        is_active=policy.is_active,
                        section=section_title,
                        text=header_prefix + body,
                        token_count=len(tokens),
                    )
                )
            else:
                step = max(1, chunk_size - chunk_overlap)
                part = 1
                for start in range(0, len(tokens), step):
                    window = tokens[start : start + chunk_size]
                    if not window:
                        break
                    chunk_text = header_prefix + " ".join(window)
                    chunks.append(
                        PolicyChunk(
                            chunk_id=f"{policy.doc_id}-S{sec_idx}-C{part}",
                            doc_id=policy.doc_id,
                            policy_name=policy.policy_name,
                            category=policy.category,
                            version=policy.version,
                            effective_date=policy.effective_date,
                            is_active=policy.is_active,
                            section=section_title,
                            text=chunk_text,
                            token_count=len(window),
                        )
                    )
                    part += 1
                    if start + chunk_size >= len(tokens):
                        break

    return chunks
