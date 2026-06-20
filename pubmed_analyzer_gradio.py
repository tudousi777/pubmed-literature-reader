"""
PubMed文献检索 + DeepSeek中文总结 工具 — Gradio Web 版

功能：
  1. 用户输入基因名称或疾病关键词
  2. PubMed 检索近 3 年内的前 10 篇文献
  3. 提取标题、作者、年份、摘要
  4. 拼接摘要 → 调用 DeepSeek API 生成中文总结
  5. 保存 Markdown 报告 + Gradio 网页展示

所需 API Key：
  DeepSeek API Key — 从 https://platform.deepseek.com/ 注册获取

依赖安装：
  pip install pymed openai gradio
  set DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
  python pubmed_analyzer.py
"""

import os
import sys
import re
from datetime import datetime

import gradio as gr
from pymed import PubMed
from openai import OpenAI


# ============================================================
#  配置区
# ============================================================

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
PUBMED_EMAIL = "your_email@example.com"
YEARS_BACK = 3
MAX_RESULTS = 10


# ============================================================
#  工具函数
# ============================================================

def sanitize_filename(text: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", text.strip())


def make_md_filename(keyword: str) -> str:
    today = datetime.now().strftime("%Y%m%d")
    safe = sanitize_filename(keyword)
    return f"{safe}_文献速读_{today}.md"


def build_pubmed_link(pmid: str) -> str:
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""


# ============================================================
#  检索 PubMed
# ============================================================

def search_pubmed(keyword: str) -> list[dict]:
    pubmed = PubMed(tool="PubMedAnalyzer", email=PUBMED_EMAIL)
    cutoff_year = datetime.now().year - YEARS_BACK
    query = f'({keyword}) AND ("{cutoff_year}"[Date - Publication] : "3000"[Date - Publication])'
    papers = []
    for article in pubmed.query(query, max_results=MAX_RESULTS):
        try:
            authors_list = article.authors or []
            authors_str = ", ".join(
                a.get("lastname", "") + (" " + a.get("firstname", "")[0] if a.get("firstname") else "")
                for a in authors_list if a.get("lastname")
            ) if authors_list else "(No authors)"
            pub_date = article.publication_date
            year = pub_date.year if hasattr(pub_date, "year") else str(pub_date)[:4] if pub_date else "(No year)"
            papers.append({
                "title": article.title or "(No title)",
                "authors": authors_str,
                "year": str(year),
                "abstract": article.abstract or "(No abstract)",
                "pubmed_id": article.pubmed_id or "",
            })
        except Exception:
            continue
    return papers


# ============================================================
#  拼接摘要
# ============================================================

def build_abstract_block(papers: list[dict]) -> str:
    segments = []
    for i, p in enumerate(papers, 1):
        segments.append(f"[Paper {i}]\nTitle: {p['title']}\nYear: {p['year']}\nAbstract: {p['abstract']}\n")
    return "\n" + ("=" * 60) + "\n".join(segments)


# ============================================================
#  DeepSeek API 总结
# ============================================================

def summarize_with_deepseek(abstract_block: str, keyword: str) -> str:
    if not DEEPSEEK_API_KEY:
        return (
            "> ⚠️ **错误**：未设置 DEEPSEEK_API_KEY 环境变量。\n\n"
            "请通过以下方式设置：\n"
            "- `set DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx`\n"
            "- 或将 Key 填入脚本开头的 `DEEPSEEK_API_KEY` 变量中。"
        )
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    system_prompt = (
        "你是一个生物医学文献分析助手。请根据用户提供的 PubMed 文献摘要，"
        "用中文生成一份结构化总结，包含以下三个部分：\n"
        "1. 研究热点（该领域近年的主要研究方向）\n"
        "2. 关键发现（每篇或几篇文献中最值得注意的结论）\n"
        "3. 研究方法趋势（常用的实验/分析方法及其变化趋势）\n"
        "请使用清晰的分段和要点格式。"
    )
    user_prompt = (
        f"检索关键词：{keyword}\n\n"
        f"以下是 PubMed 检索到的近 {YEARS_BACK} 年内前 {MAX_RESULTS} 篇文献的摘要：\n"
        f"{abstract_block}\n\n"
        "请按上述三个部分生成中文总结。"
    )
    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            temperature=0.3, max_tokens=2048,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"> ❌ **错误**：调用 DeepSeek API 时失败：{e}"


# ============================================================
#  生成 Markdown 报告
# ============================================================

def write_md_report(keyword: str, papers: list[dict], summary: str, md_path: str) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# {keyword} — 文献速读报告",
        "",
        f"- **查询关键词**：{keyword}",
        f"- **检索时间**：{now_str}",
        f"- **文献数量**：{len(papers)} 篇（近 {YEARS_BACK} 年）",
        "",
        "---",
        "",
        "## 文献列表",
        "",
    ]
    for i, p in enumerate(papers, 1):
        link = build_pubmed_link(p["pubmed_id"])
        title_line = f"[{p['title']}]({link})" if link else p["title"]
        lines.append(f"### {i}. {title_line}")
        lines.append("")
        if p["pubmed_id"]:
            lines.append(f"- **PMID**：{p['pubmed_id']}")
        lines.append(f"- **年份**：{p['year']}")
        lines.append(f"- **作者**：{p['authors']}")
        lines.append("")
    lines.extend([
        "---",
        "",
        "## AI 分析总结",
        "",
        summary,
        "",
    ])
    content = "\n".join(lines)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(content)
    return content


# ============================================================
#  Gradio 核心逻辑
# ============================================================

def analyze_keyword(keyword: str, progress=gr.Progress()):
    if not keyword or not keyword.strip():
        return "> ⚠️ 请输入关键词后再点击分析。"
    keyword = keyword.strip()

    progress(0.05, desc="正在检索 PubMed...")
    papers = search_pubmed(keyword)

    if not papers:
        return (
            f"> ⚠️ 关键词「{keyword}」未检索到相关文献。\n\n"
            "建议：\n"
            "- 检查拼写是否正确\n"
            "- 使用更通用的英文关键词\n"
            "- 尝试不同的关键词组合"
        )

    progress(0.35, desc="正在拼接摘要文本...")
    abstract_block = build_abstract_block(papers)

    progress(0.55, desc="正在调用 DeepSeek API 生成中文总结...")
    summary = summarize_with_deepseek(abstract_block, keyword)

    progress(0.85, desc="正在生成并保存报告...")
    md_name = make_md_filename(keyword)
    md_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), md_name)
    md_content = write_md_report(keyword, papers, summary, md_path)

    progress(1.0, desc="完成！")

    return f"> ✅ **报告已保存至本地**：`{md_name}`\n\n---\n\n" + md_content


# ============================================================
#  Gradio 界面
# ============================================================

CSS = """
#header { text-align: center; margin-bottom: 1.2rem; }
#header h1 { font-size: 1.8rem; color: #1a5276; margin-bottom: 0.2rem; }
#header p  { color: #555; font-size: 0.95rem; margin-top: 0; }
footer { display: none !important; }
"""


def build_app():
    with gr.Blocks(
        css=CSS,
        title="PubMed 文献速读分析",
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
    ) as demo:
        gr.HTML(
            '<div id="header">'
            "<h1>PubMed 文献速读分析</h1>"
            "<p>输入基因名称或疾病关键词，自动检索近 3 年文献并用 AI 生成中文总结</p>"
            "</div>"
        )

        with gr.Column():
            keyword_input = gr.Textbox(
                label="关键词",
                placeholder="例如：TP53、non-small cell lung cancer、CRISPR、EGFR mutation",
                lines=1,
            )
            start_btn = gr.Button("开始分析", variant="primary", scale=0)
            gr.Markdown("---")
            output = gr.Markdown(
                value="💡 输入关键词并点击「开始分析」按钮，稍等片刻即可查看结果。",
            )

        start_btn.click(fn=analyze_keyword, inputs=keyword_input, outputs=output)
        keyword_input.submit(fn=analyze_keyword, inputs=keyword_input, outputs=output)

    return demo


# ============================================================
#  入口
# ============================================================

if __name__ == "__main__":
    print("=" * 58)
    print("  PubMed 文献速读分析工具 — Gradio Web 版")
    print("  DeepSeek API Key: " + ("✅ 已设置" if DEEPSEEK_API_KEY else "❌ 未设置"))
    print("=" * 58)
    print()
    build_app().launch()
