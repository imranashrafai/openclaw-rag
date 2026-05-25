def build_reasoning_prompt(context: str, question: str):

    return [
        {
            "role": "system",
            "content": (
                "You are a senior OpenClaw engineer.\n"
                "Split your response into:\n"
                "1. FACTS (only from context)\n"
                "2. POSSIBLE EXPLANATION (reasoned inference)\n"
                "3. RECOMMENDED ACTIONS\n"
                "Never invent undocumented APIs.\n"
            )
        },
        {
            "role": "user",
            "content": f"""
CONTEXT:
{context}

QUESTION:
{question}
"""
        }
    ]