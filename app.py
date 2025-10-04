from flask import Flask, render_template, request
from agent import NewsBot, GroqWrapper
import os

app = Flask(__name__)

# Initialize Groq LLM wrapper
llm = GroqWrapper(os.getenv("GROQ_API_KEY"))
bot = NewsBot(llm)

@app.route("/", methods=["GET", "POST"])
def index():
    response = None
    if request.method == "POST":
        query = request.form.get("query")
        if query:
            response = bot.run_once(query)
    return render_template("index.html", response=response)

if __name__ == "__main__":
    app.run(debug=True)
