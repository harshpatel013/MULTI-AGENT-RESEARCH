from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field

load_dotenv()

class Source(BaseModel):
    title: str
    url: str

class ResearchResult(BaseModel):
    summary: str = Field(description="Short summary of the answer")
    key_points: list[str] = Field(description="3 to 5 findings, each ending with [n] citing a source number")
    sources: list[Source] = Field(description="Title and URL of every source cited")
    confidence: str = Field(description="high, medium or low")

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
researcher = llm.with_structured_output(ResearchResult, method="json_schema").with_retry(stop_after_attempt=3)
search = TavilySearch(max_results=5)

def web_search(question: str) -> str:
    results = search.invoke(question)["results"]
    lines = []
    for i, r in enumerate(results, start=1):
        lines.append(f"[{i}] {r['title']}\nURL: {r['url']}\n{r['content']}\n")
    return "\n".join(lines)

def research(question: str) -> ResearchResult:
    sources_text = web_search(question)
    print("=== SEARCH RESULTS ===\n", sources_text[:1000], "\n======")

    messages = [
        ("system",
         "You are a careful research assistant. Use ONLY the numbered sources given, never your own memory. "
         "Every key point MUST end with a citation like [1] or [2]. "
         "The sources list MUST contain the title and URL of every source you cited. "
         "If the sources don't answer the question, say so and set confidence to low."
         "Sources marked [Dn] come from the user's own documents. ALWAYS use and cite them when relevant, "
         "keep the [Dn] label as-is, and list them in sources with the file and page as the URL. "),
        ("human", f"Question: {question}\n\nSources:\n{sources_text}"),
    ]
    result = researcher.invoke(messages)

    if not result.sources:
        print("WARNING: answer has no sources, don't trust it!")
    return result

if __name__ == "__main__":
    question = input("Ask a research question: ")
    result = research(question)
    print("SUMMARY:", result.summary)
    print("CONFIDENCE:", result.confidence)
    for p in result.key_points:
        print("-", p)
    print("\nSOURCES:")
    for s in result.sources:
        print(f"* {s.title} - {s.url}")