"""
llm_client.py  —  SupplyMind AI v3
Groq llama-3.3-70b client used by all agents.
Falls back gracefully if Groq not installed or no API key.
"""

import os, json, re

_client    = None
_available = False

try:
    from groq import Groq
    key = os.getenv("GROQ_API_KEY", "")
    if key:
        _client    = Groq(api_key=key)
        _available = True
except Exception:
    pass

MODEL = "llama-3.3-70b-versatile"


def is_available() -> bool:
    return _available


def _call(system: str, user: str, max_tokens: int = 900, temperature: float = 0.2) -> str:
    if not _available:
        return ""
    try:
        resp = _client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system
                 + "\n\nCRITICAL: respond ONLY with valid JSON. No markdown. Start with { end with }."},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  ⚠️  LLM error: {e}")
        return ""


def parse_json(raw: str, fallback: dict) -> dict:
    if not raw:
        return fallback
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    print(f"  ⚠️  JSON parse failed, using fallback. Raw: {raw[:80]}")
    return fallback


def deliberate(agent_name: str, system: str, state: dict,
               memory_text: str, extra: str = "") -> dict:
    user = (
        f"Current observations:\n{json.dumps(state, indent=2, default=str)}\n\n"
        f"Relevant memory:\n{memory_text}\n\n"
        f"{extra}\n\nRespond with your decision as JSON."
    )
    return _call(system, user)


def negotiate(sender: str, receiver: str, receiver_system: str,
              proposal: dict, message: str, round_num: int = 1) -> dict:
    if not _available:
        return {"negotiation_outcome": "ACCEPT", "reasoning": "no LLM",
                "updated_proposal": proposal, "reply_message": "Acknowledged."}
    system = (
        f"You are {receiver}, negotiation round {round_num}/3. "
        f"A message from {sender} challenges your decision. "
        "Respond with JSON: {negotiation_outcome, reasoning, updated_proposal, reply_message}. "
        "negotiation_outcome must be ACCEPT | ADJUST | REJECT. "
        "In round 3 you MUST reach a final decision."
    )
    user = (
        f"Your proposal:\n{json.dumps(proposal, indent=2, default=str)}\n\n"
        f"Message from {sender}:\n{message}"
    )
    raw = _call(system, user, max_tokens=500)
    return parse_json(raw, {"negotiation_outcome": "ACCEPT", "reasoning": "parse failed",
                             "updated_proposal": proposal, "reply_message": "Acknowledged."})


def vote(agent_name: str, system: str, all_proposals: dict, state: dict) -> dict:
    if not _available:
        return {"vote": "AGREE", "reasoning": "no LLM",
                "challenged_agent": None, "counter_proposal": None}
    user = (
        f"All agent proposals:\n{json.dumps(all_proposals, indent=2, default=str)}\n\n"
        f"Your observation:\n{json.dumps(state, indent=2, default=str)}\n\n"
        "Vote AGREE or DISAGREE. JSON: {vote, challenged_agent, reasoning, counter_proposal}"
    )
    raw = _call(system, user, max_tokens=400)
    return parse_json(raw, {"vote": "AGREE", "reasoning": "parse failed",
                            "challenged_agent": None, "counter_proposal": None})
