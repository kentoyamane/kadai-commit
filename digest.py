"""
日次株式ダイジェスト (じっちゃま流)

使い方:
  ANTHROPIC_API_KEY=sk-... python digest.py

出力:
  output/YYYY-MM-DD/note.md     - note 記事下書き
  output/YYYY-MM-DD/tweets.md   - カテゴリ別ツイート 6 本

毎朝 7:00 (JST) 自動実行する場合の cron 例:
  0 7 * * * cd /path/to/repo && /usr/bin/env ANTHROPIC_API_KEY=... python3 digest.py >> digest.log 2>&1
"""

import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import feedparser
import yfinance as yf
from anthropic import Anthropic

JST = timezone(timedelta(hours=9))

INDICES = {
    "S&P500": "^GSPC",
    "NASDAQ": "^IXIC",
    "Nikkei225": "^N225",
    "TOPIX_ETF": "1306.T",
    "VIX": "^VIX",
    "USDJPY": "JPY=X",
}

RSS_FEEDS = {
    "jp": [
        "https://assets.wor.jp/rss/rdf/reuters/business.rdf",
        "https://kabutan.jp/news/rss.php",
        "https://news.yahoo.co.jp/rss/topics/business.xml",
    ],
    "us": [
        "https://feeds.finance.yahoo.com/rss/2.0/category-stocks?lang=en-US&region=US",
        "https://www.marketwatch.com/feeds/topstories",
    ],
}


def fetch_indices() -> dict:
    data = {}
    for name, ticker in INDICES.items():
        try:
            hist = yf.Ticker(ticker).history(period="5d")
            if len(hist) >= 2:
                close = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2])
                pct = (close - prev) / prev * 100 if prev else 0.0
                data[name] = {
                    "close": round(close, 2),
                    "prev_close": round(prev, 2),
                    "change_pct": round(pct, 2),
                }
            else:
                data[name] = {"error": "insufficient history"}
        except Exception as e:
            data[name] = {"error": str(e)[:100]}
    return data


def fetch_news(max_per_feed: int = 20) -> dict:
    items = {"jp": [], "us": []}
    for region, feeds in RSS_FEEDS.items():
        for url in feeds:
            try:
                d = feedparser.parse(url)
                for entry in d.entries[:max_per_feed]:
                    items[region].append({
                        "title": (entry.get("title") or "").strip(),
                        "summary": (entry.get("summary") or "")[:400],
                        "link": entry.get("link", ""),
                        "published": entry.get("published", ""),
                    })
            except Exception:
                continue
    return items


def build_prompt(indices: dict, news: dict, today: str) -> str:
    return f"""あなたは「じっちゃま」風の投資解説家です。

基本姿勢:
- S&P500 / NASDAQ を軸とした指数中心の長期投資
- 売上 & EPS の両方をビートし、ガイダンスを上方修正した銘柄 (好決算) を愛する
- VIX を市場心理の温度計として重視 (~15 平穏 / 15-20 通常 / 20-30 警戒 / 30+ 買い場)
- 「基本は指数、刺身のツマで個別」

以下の本日のデータをもとに、IT・製造・素材セクターを中心に日次ダイジェストを作ってください。
日付: {today}

# データ

## 指数・VIX・為替
{json.dumps(indices, ensure_ascii=False, indent=2)}

## 日本のニュース (抜粋)
{json.dumps(news['jp'][:30], ensure_ascii=False, indent=2)}

## 米国のニュース (抜粋)
{json.dumps(news['us'][:30], ensure_ascii=False, indent=2)}

# 出力フォーマット

厳密に以下の JSON 形式のみで返してください。コードフェンス (```) や前置き・後置きの文字列は一切不要です。

{{
  "note_markdown": "<note 記事下書き全文 (Markdown)。下記 1-6 のセクションを必ず含める>",
  "tweets": [
    {{"category": "1. マクロ概況", "text": "<280字以内>"}},
    {{"category": "2. VIX判定", "text": "<280字以内>"}},
    {{"category": "3. 指数vs個別", "text": "<280字以内>"}},
    {{"category": "4. 好決算ピック", "text": "<280字以内>"}},
    {{"category": "5. セクターニュース", "text": "<280字以内>"}},
    {{"category": "6. 学習メモ", "text": "<280字以内>"}}
  ]
}}

# note 記事の構成 (1-6)

1. **マクロ概況** — S&P500 / NASDAQ / 日経225 / TOPIX / VIX / USDJPY の前日比と所感
2. **VIX判定** — VIX の現在値を「~15 平穏 / 15-20 通常 / 20-30 警戒 / 30+ 買い場」で位置づけ、所感
3. **指数vs個別** — 「基本は指数、刺身のツマで個別」の文脈で本日のピック (該当なしなら "本日該当なし")
4. **好決算ピック** — IT/製造/素材で売上&EPS両ビート + ガイダンス上方修正の銘柄 (該当なしなら "本日該当なし")
5. **セクターニュース** — IT / 製造 / 素材それぞれの重要トピックを 2-3 件ずつ
6. **学習メモ** — 本日の値動きから読み取れる投資ロジックを 1 ポイント

各ツイートは 280 字以内、ハッシュタグ (#株式投資 #日本株 #米国株 など) を 1-2 個入れてください。
"""


def summarize(prompt: str) -> dict:
    client = Anthropic()
    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=16000,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in response.content if b.type == "text").strip()

    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.rstrip().endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()
        if text.startswith("json"):
            text = text[4:].strip()

    return json.loads(text)


def write_outputs(result: dict, out_dir: Path, today: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "note.md").write_text(result["note_markdown"], encoding="utf-8")

    lines = [f"# 本日のツイート ({today})", ""]
    for t in result["tweets"]:
        lines += [
            f"## {t['category']}",
            "",
            t["text"],
            "",
            f"({len(t['text'])} 字)",
            "",
            "---",
            "",
        ]
    (out_dir / "tweets.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY が未設定です。", file=sys.stderr)
        sys.exit(1)

    today = datetime.now(JST).strftime("%Y-%m-%d")
    print(f"[{today}] データ取得中...", flush=True)

    indices = fetch_indices()
    news = fetch_news()
    print(
        f"  指数: {len(indices)} / 日本ニュース: {len(news['jp'])} / 米ニュース: {len(news['us'])}",
        flush=True,
    )

    print("Claude に要約・記事化を依頼中...", flush=True)
    result = summarize(build_prompt(indices, news, today))

    out_dir = Path("output") / today
    write_outputs(result, out_dir, today)
    print(f"完了: {out_dir}/note.md, {out_dir}/tweets.md")


if __name__ == "__main__":
    main()
