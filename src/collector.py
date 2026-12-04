import json
import os
import time
import requests
from datetime import datetime, timezone

AI_KEYWORDS = [
    "ai", "llm", "agent", "mcp", "rag", "fine-tuning", "qlora", "transformer",
    "inference", "benchmark", "eval", "prompt", "diffusion", "multimodal",
    "openai", "anthropic", "claude", "gemini", "llama", "deepseek", "qwen",
    "mistral", "hugging face", "bedrock", "vllm", "ollama", "pytorch", "cuda"
]

def fetch_hn_top_stories(limit: int = 50) -> list[dict]:
    """Hacker News公式APIから注目記事とトップコメントを取得する"""
    base_url = "https://hacker-news.firebaseio.com/v0"
    resp = requests.get(f"{base_url}/topstories.json", timeout=10)
    resp.raise_for_status()
    story_ids = resp.json()[:limit]

    collected = []
    for item_id in story_ids:
        item_resp = requests.get(f"{base_url}/item/{item_id}.json", timeout=10)
        if item_resp.status_code != 200:
            continue
        item = item_resp.json()
        if not item or item.get("type") != "story" or "url" not in item:
            continue

        title = item.get("title", "")
        title_lower = title.lower()

        if not any(kw in title_lower for kw in AI_KEYWORDS):
            continue

        top_comments = []
        for kid_id in item.get("kids", [])[:3]:
            c_resp = requests.get(f"{base_url}/item/{kid_id}.json", timeout=10)
            if c_resp.status_code == 200:
                c_data = c_resp.json()
                if c_data and c_data.get("text"):
                    top_comments.append(c_data["text"][:400])

        collected.append({
            "source": "Hacker News",
            "id": f"hn_{item_id}",
            "title": title,
            "url": item["url"],
            "hn_discussion_url": f"https://news.ycombinator.com/item?id={item_id}",
            "score": item.get("score", 0),
            "comments_count": item.get("descendants", 0),
            "top_comments_snippet": top_comments,
            "fetched_at": datetime.now(timezone.utc).isoformat()
        })
        time.sleep(0.1)

    return collected

if __name__ == "__main__":
    print("Hacker News から AI 関連の一次情報を収集中...")
    articles = fetch_hn_top_stories(limit=50)
    os.makedirs("aie_pjt03_news_hub/data", exist_ok=True)
    output_path = "aie_pjt03_news_hub/data/raw_articles.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
    print(f"完了: {len(articles)} 件の記事を {output_path} に保存しました。")