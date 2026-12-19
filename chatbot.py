import json
import random
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CONFIDENCE_THRESHOLD = 0.25
INTENTS_FILE = "intents.json"
LOG_FILE = "chat_history.txt"


def load_intents(filepath: str):
    """Load intents JSON and flatten patterns for TF-IDF training."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    patterns = []
    tags = []
    intent_map = {}

    for intent in data["intents"]:
        tag = intent["tag"]
        intent_map[tag] = intent
        for pattern in intent["patterns"]:
            patterns.append(pattern.lower())
            tags.append(tag)

    return patterns, tags, intent_map


def log_message(user_text: str, bot_text: str, tag: str, score: float):
    """Append each conversation turn with timestamp to chat_history.txt."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as log:
        log.write(f"[{timestamp}] USER: {user_text}\n")
        log.write(f"[{timestamp}] BOT ({tag} | score={score:.2f}): {bot_text}\n\n")


def get_response(user_input: str, vectorizer, pattern_matrix, tags, intent_map, current_context):
    """Match user input to best intent using TF-IDF + Cosine Similarity."""
    cleaned = user_input.lower().strip()
    user_vec = vectorizer.transform([cleaned])
    similarities = cosine_similarity(user_vec, pattern_matrix)[0]

    best_idx = similarities.argmax()
    best_score = float(similarities[best_idx])
    best_tag = tags[best_idx]
    matched_intent = intent_map[best_tag]
    if best_score < CONFIDENCE_THRESHOLD:
        fallback = (
            "I'm not sure I understood that. You can ask me about "
            "pricing, working hours, location, refunds, order status, or support."
        )
        return fallback, current_context, "fallback", best_score

    required_context = matched_intent.get("context_filter")
    if required_context and required_context != current_context:
        return (
            "Could you clarify what you're referring to? Try asking about our pricing or support.",
            None,
            "fallback",
            best_score,
        )

    reply = random.choice(matched_intent["responses"])
    return reply, best_tag, best_tag, best_score


def main():
    patterns, tags, intent_map = load_intents(INTENTS_FILE)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    pattern_matrix = vectorizer.fit_transform(patterns)

    print("=== AI Support Chatbot ===")
    print("Type your message below (type 'quit' or 'exit' to stop).\n")

    context = None
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue

        reply, context, tag, score = get_response(
            user_input, vectorizer, pattern_matrix, tags, intent_map, context
        )
        print(f"Bot: {reply}\n")
        log_message(user_input, reply, tag, score)

        if tag == "goodbye":
            break


if __name__ == "__main__":
    main()