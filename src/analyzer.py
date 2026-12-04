import json
import os
import boto3
from pydantic import BaseModel, Field

# 構造化出力（Structured Outputs）用のスキーマ定義
class ArticleAnalysis(BaseModel):
    is_relevant: bool = Field(description="AIエンジニアリング実践講座の講義内容と関連が高いか")
    lecture_id: int = Field(description="最も関連する講義回の番号（1〜13）。関連が薄い場合は0")
    lecture_title: str = Field(description="最も関連する講義回のタイトル")
    summary_ja: str = Field(description="記事の簡潔な日本語要約（150文字程度）")
    learning_point: str = Field(description="受講生にとっての着目ポイント・講義との結びつき（150文字程度）")
    discussion_prompt: str = Field(description="受講生同士の議論を促す問いかけ（1文）")

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def analyze_articles():
    lectures = load_json("aie_pjt03_news_hub/config/lectures.json")
    articles = load_json("aie_pjt03_news_hub/data/raw_articles.json")

    lectures_text = "\n".join(
        [f"- 第{l['id']}回 ({l['title']}): キーワード={', '.join(l['keywords'])}" for l in lectures]
    )

    # Amazon Bedrock クライアント（講座提供AWS環境のデフォルトリージョン想定）
    client = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
    model_id = os.getenv("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0")

    results = []
    for idx, art in enumerate(articles, 1):
        print(f"[{idx}/{len(articles)}] 分析中: {art['title']}")
        comments_str = "\n".join(art.get("top_comments_snippet", [])) or "コメントなし"

        prompt = f"""あなたは東京大学松尾・岩澤研究室「AIエンジニアリング実践講座」のTA（ティーチングアシスタント）です。
以下の海外テックニュース（英語一次情報）とエンジニアの反応コメントを読み、講義一覧と照らし合わせて分析してください。

【講義一覧とキーワード】
{lectures_text}

【対象記事】
タイトル: {art['title']}
URL: {art['url']}
Hacker Newsでの注目コメント抜粋:
{comments_str}

【出力ルール】
必ず以下のJSON形式のみで出力してください（マークダウンのコードブロック記号は不要です）。
{{
  "is_relevant": trueまたはfalse,
  "lecture_id": 1から13の整数（関連なしは0）,
  "lecture_title": "該当する講義タイトル",
  "summary_ja": "記事内容と議論の要点の日本語要約（150字以内・記事本文の転載は不可）",
  "learning_point": "講義のどの概念とどう結びつくか、受講生の学びのポイント（150字以内）",
  "discussion_prompt": "受講生が自分の研究や業務に引き寄せて考えたくなる問いかけ（1文）"
}}"""

        try:
            response = client.converse(
                modelId=model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"temperature": 0.2, "maxTokens": 800}
            )
            raw_text = response["output"]["message"]["content"][0]["text"].strip()
            # JSON部分のみ抽出
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

            parsed = ArticleAnalysis.model_validate_json(raw_text)
            if parsed.is_relevant and 1 <= parsed.lecture_id <= 13:
                results.append({
                    **art,
                    "analysis": parsed.model_dump()
                })
        except Exception as e:
            print(f"  スキップ（エラー）: {e}")

    output_path = "aie_pjt03_news_hub/data/analyzed_articles.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n完了: 講義と関連の高い {len(results)} 件を {output_path} に保存しました。")

if __name__ == "__main__":
    analyze_articles()