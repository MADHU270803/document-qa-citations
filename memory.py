from dotenv import load_dotenv
from groq import Groq

from rag import MODEL

load_dotenv()


def standalone_question(question: str, history: list) -> str:
    """Rewrite a follow-up so that it makes sense without the chat history."""
    if not history:
        return question  # first question: no extra API call

    chat = "\n".join(f"User: {q}\nAssistant: {r['answer']}" for q, r in history[-3:])
    response = Groq().chat.completions.create(
        model=MODEL,
        reasoning_effort="low",
        messages=[
            {"role": "system", "content":
                    "Rewrite the last question as a complete, specific question for a "
                "document search. Words like 'what about', 'it' or 'that' depend on "
                "the chat, so replace them with what the user is asking. "
                "Example: after asking how many holidays there are, 'and for interns?' "
                "becomes 'How many holidays do interns get?' "
                "If the question is on a new topic, keep it unchanged. "
                "Return only the question. Do not answer it."},
            {"role": "user", "content": f"Chat:\n{chat}\n\nLast question: {question}"},
        ],
    )
    return (response.choices[0].message.content or "").strip() or question


if __name__ == "__main__":
    history = [("How much annual leave do I get?",
                {"answer": "You get 24 days of annual leave per year."})]
    print(standalone_question("What about sick leave?", history))