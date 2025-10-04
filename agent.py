import os
import requests
from dotenv import load_dotenv
from groq import Groq
from typing import List, Optional, Tuple

# Load environment variables
load_dotenv()
GROQ_KEY = os.getenv("GROQ_API_KEY")
NEWS_KEY = os.getenv("NEWS_API_KEY")
if not NEWS_KEY:
    print("❌ Please set NEWS_API_KEY in your .env file")
    exit(1)

def get_open_news(
    category: Optional[str] = None,
    locale: str = "us",
    limit: int = 5,
    page: int = 1
) -> List[dict]:
    """
    Fetch relavant news articles from TheNewsAPI.com open API.
    Returns a list of articles or raises an Exception on error.
    """
    url = "https://api.thenewsapi.com/v1/news/top"
    params = {
    "locale": locale,
    "limit": limit,
    "page": page,
    "api_token": os.getenv("NEWS_API_KEY")
}

    if category:
        params["categories"] = category

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        articles = data.get("data", [])
        return articles
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to fetch news: {e}")
    except ValueError:
        raise RuntimeError("Invalid response format from news API")

class GroqWrapper:
    def __init__(self, key: str):
        self.client = Groq(api_key=key)

    def summarize(self, headlines: List[str], max_tokens: int = 200, model: str = "llama-3.1-8b-instant") -> str:
        """
        explain a list of headlines into a short friendly digest using Groq LLM.
        """
        if not headlines:
            return "No headlines to summarize."

        text = "\n".join([f"- {h}" for h in headlines])
        messages = [
            {"role": "system", "content": "You are NewsBot, a helpful assistant who explains news headlines."},
            {"role": "user", "content": text}
        ]
        resp = self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens
        )
        return resp.choices[0].message.content.strip()   # ✅ fixed

class NewsBot:
    VALID_LOCALES = {"in", "gb"}
    CATEGORY_KEYWORDS = {
        "technology": {"tech", "technology"},
        "business": {"business", "finance", "economy"},
        "sports": {"sports", "football", "cricket"},
        "health": {"health", "wellness", "medicine"},
        "entertainment": {"entertainment", "movies", "music", "celebrity"},
    }

    def __init__(self, llm: GroqWrapper):
        self.llm = llm

    def parse_request(self, user_input: str) -> Tuple[str, Optional[str]]:
        """
        Parses locale and category from user input text.
        Defaults locale to 'us' if none found.
        """
        user_input = user_input.lower()
        locale = "us"
        for loc in self.VALID_LOCALES:
            if loc in user_input:
                locale = loc
                break

        category = None
        for cat, keywords in self.CATEGORY_KEYWORDS.items():
            if any(keyword in user_input for keyword in keywords):
                category = cat
                break

        return locale, category

    def format_articles(self, articles: List[dict]) -> str:
        """
        Formats articles into a readable numbered list with titles and sources.
        """
        lines = []
        for idx, article in enumerate(articles, 1):
            title = article.get("title", "No title")
            source = article.get("source", "")
            url = article.get("url", "")
            line = f"{idx}. [{title}]({url})"
            if source:
                line += f" - {source}"
            lines.append(line)
        return "\n".join(lines)

    def run_once(self, user_input: str) -> str:
        user_input = user_input.strip().lower()

        if "news" in user_input or "headline" in user_input:
            locale, category = self.parse_request(user_input)
            try:
                articles = get_open_news(category, locale)
            except Exception as e:
                return f"❌ {str(e)}"

            if not articles:
                return "No news articles found for your request."

            headlines = [a.get("title", "") for a in articles]
            summary = self.llm.summarize(headlines)
            formatted_articles = self.format_articles(articles)

            response = (
                f"📰 Latest {category or 'general'} news in {locale.upper()}:\n\n"
                f"{summary}\n\n"
                f"Read more:\n{formatted_articles}"
            )
            return response

        return (
            "I can fetch the latest news for you! Try asking something like:\n"
            "- 'Give me the latest headlines'\n"
            "- 'India technology news'\n"
            "- 'UK sports updates'"
        )

if __name__ == "__main__":
    if not GROQ_KEY:
        print("❌ Please set GROQ_API_KEY in your .env file")
        exit(1)

    llm = GroqWrapper(GROQ_KEY)
    bot = NewsBot(llm)

    print("🗞️ Conversational NewsBot started! Ask me for news like 'latest headlines', 'India business news', or 'US sports updates'. Type 'exit' or 'quit' to stop.")

    while True:
        inp = input("You: ")
        if inp.strip().lower() in {"exit", "quit"}:
            break
        try:
            output = bot.run_once(inp)
            print("NewsBot:", output, "\n")
        except Exception as err:
            print(f"⚠️ Error: {err}\n")
