"""
PubMed文献检索 + DeepSeek中文总结 工具

功能：
  1. 用户输入基因名称或疾病关键词
  2. 通过 PubMed 检索近 3 年内的前 10 篇相关文献
  3. 提取每篇文献的标题、作者、发表年份、摘要
  4. 将摘要拼接为文本块
  5. 调用 DeepSeek API 生成中文总结（研究热点、关键发现、研究方法趋势）
  6. 将结果保存为 Markdown 文件：{关键词}_文献速读_YYYYMMDD.md
  7. 终端打印概览

所需 API Key：
  1. DeepSeek API Key — 从 https://platform.deepseek.com/ 注册获取

使用方法：
  pip install pymed openai
  set DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx
  python pubmed_analyzer.py
"""
import os
os.environ["DEEPSEEK_API_KEY"] = "sk-4c3822849e0a435dabd5887c81598a72"
os.environ["DEEPSEEK_BASE_URL"] = "https://api.deepseek.com/v1"
import os
import sys
import re
from datetime import datetime

from pymed import PubMed
from openai import OpenAI


# ============================================================
#  配置区
# ============================================================

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
PUBMED_EMAIL = "your_email@example.com"  # 可改成自己的真实邮箱
YEARS_BACK = 3
MAX_RESULTS = 10


# ============================================================
#  工具函数
# ============================================================

def sanitize_filename(text: str) -> str:
    """去除不适合作为文件名的字符（\\ / : * ? " < > |）。"""
    return re.sub(r'[\\/:*?"<>|]', "_", text.strip())


def make_md_filename(keyword: str) -> str:
    """根据关键词和当天日期生成 Markdown 文件名。"""
    today = datetime.now().strftime("%Y%m%d")
    safe = sanitize_filename(keyword)
    return f"{safe}_文献速读_{today}.md"


def build_pubmed_link(pmid: str) -> str:
    """通过 PMID 拼接 PubMed 链接。"""
    return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""


# ============================================================
#  第一步：检索 PubMed
# ============================================================

def search_pubmed(keyword: str) -> list[dict]:
    """检索 PubMed，返回最近 YEARS_BACK 年的前 MAX_RESULTS 篇文献。"""
    pubmed = PubMed(tool="PubMedAnalyzer", email=PUBMED_EMAIL)

    cutoff_year = datetime.now().year - YEARS_BACK
    query = f'({keyword}) AND ("{cutoff_year}"[Date - Publication] : "3000"[Date - Publication])'

    results = pubmed.query(query, max_results=MAX_RESULTS)

    papers = []
    for article in results:
        try:
            title = article.title or "(No title)"

            authors_list = article.authors or []
            authors_str = ", ".join(
                a.get("lastname", "")
                + (" " + a.get("firstname", "")[0] if a.get("firstname") else "")
                for a in authors_list
                if a.get("lastname")
            ) if authors_list else "(No authors)"

            pub_date = article.publication_date
            if pub_date:
                year = pub_date.year if hasattr(pub_date, "year") else str(pub_date)[:4]
            else:
                year = "(No year)"

            abstract = article.abstract or "(No abstract)"

            papers.append({
                "title": title,
                "authors": authors_str,
                "year": str(year),
                "abstract": abstract,
                "pubmed_id": article.pubmed_id or "",
            })
        except Exception:
            continue

    return papers


# ============================================================
#  第二步：拼接摘要
# ============================================================

def build_abstract_block(papers: list[dict]) -> str:
    """将所有摘要拼接成带序号的文本块，供 LLM 分析。"""
    segments = []
    for i, p in enumerate(papers, 1):
        segments.append(
            f"[Paper {i}]\n"
            f"Title: {p['title']}\n"
            f"Year: {p['year']}\n"
            f"Abstract: {p['abstract']}\n"
        )
    return "\n" + ("=" * 60) + "\n".join(segments)


# ============================================================
#  第三步：调用 DeepSeek API 生成中文总结
# ============================================================

def summarize_with_deepseek(abstract_block: str, keyword: str) -> str:
    """将拼接好的摘要文本发给 DeepSeek，取回结构化中文总结。"""
    if not DEEPSEEK_API_KEY:
        return (
            "【错误】未设置 DEEPSEEK_API_KEY 环境变量。\n"
            "请通过以下方式设置：\n"
            "  set DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx\n"
            "或将 Key 填入脚本开头的 DEEPSEEK_API_KEY 变量中。"
        )

    client = OpenAI(api_key="sk-4c3822849e0a435dabd5887c81598a72", base_url="https://api.deepseek.com/v1")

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
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            max_tokens=2048,
            stream=False,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"【错误】调用 DeepSeek API 时失败：{e}"


# ============================================================
#  第四步：生成 Markdown 报告
# ============================================================

def write_md_report(keyword: str, papers: list[dict], summary: str, md_path: str):
    """将检索结果和 AI 总结写入格式化的 Markdown 文件。"""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []
    lines.append(f"# {keyword} — 文献速读报告")
    lines.append("")
    lines.append(f"- **查询关键词**：{keyword}")
    lines.append(f"- **检索时间**：{now_str}")
    lines.append(f"- **文献数量**：{len(papers)} 篇（近 {YEARS_BACK} 年）")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 文献列表")
    lines.append("")

    for i, p in enumerate(papers, 1):
        pmid = p["pubmed_id"]
        link = build_pubmed_link(pmid)
        title_line = f"[{p['title']}]({link})" if link else p["title"]
        lines.append(f"### {i}. {title_line}")
        lines.append("")
        lines.append(f"- **PMID**：{pmid}" if pmid else "")
        lines.append(f"- **年份**：{p['year']}")
        lines.append(f"- **作者**：{p['authors']}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## AI 分析总结")
    lines.append("")
    lines.append(summary)
    lines.append("")

    content = "\n".join(lines)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(content)


# ============================================================
#  第五步：终端输出
# ============================================================

def print_terminal_output(papers: list[dict], summary: str):
    """在终端打印检索概览和 AI 总结。"""
    print("\n" + "=" * 72)
    print(f"  共检索到 {len(papers)} 篇文献")
    print("=" * 72)
    for i, p in enumerate(papers, 1):
        print(f"\n--- 文献 #{i} ---")
        if p["pubmed_id"]:
            print(f"  PMID  : {p['pubmed_id']}")
        print(f"  标题  : {p['title']}")
        print(f"  年份  : {p['year']}")
        print(f"  作者  : {p['authors']}")
        preview = p["abstract"][:180] + "..." if len(p["abstract"]) > 180 else p["abstract"]
        print(f"  摘要  : {preview}")
    print("=" * 72)

    print("\n" + "=" * 72)
    print("  DeepSeek 中文分析总结")
    print("=" * 72)
    print(summary)
    print("=" * 72 + "\n")


# ============================================================
#  主流程
# ============================================================

def main():
    print("=" * 72)
    print("  PubMed 文献检索 + DeepSeek 中文总结工具")
    print("=" * 72)

    keyword = input("\n请输入基因名称或疾病关键词（如 TP53 / non-small cell lung cancer）: ").strip()
    if not keyword:
        print("关键词不能为空，退出。")
        sys.exit(1)

    print(f"\n  正在检索 PubMed（关键词: {keyword}，近 {YEARS_BACK} 年，前 {MAX_RESULTS} 篇）...")
    papers = search_pubmed(keyword)

    if not papers:
        print("  未检索到相关文献，请尝试更换关键词。")
        sys.exit(0)

    print(f"  检索完成，共找到 {len(papers)} 篇文献。")

    print("\n  正在拼接摘要文本...")
    abstract_block = build_abstract_block(papers)

    print("  正在调用 DeepSeek API 生成中文总结...")
    summary = summarize_with_deepseek(abstract_block, keyword)

    # 终端输出
    print_terminal_output(papers, summary)

    # 保存 Markdown
    md_name = make_md_filename(keyword)
    md_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), md_name)
    write_md_report(keyword, papers, summary, md_path)
    print(f"  报告已保存为：{md_name}")

    print("  完成！")


if __name__ == "__main__":
    main()
