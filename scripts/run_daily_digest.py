#!/usr/bin/env python3
"""
Daily LLM Inference Optimization & Systems Paper Digest for GitHub Actions.

Zero external dependencies (Python 3.11+ standard library only):
1. Fetches recent papers from arXiv API and HuggingFace Daily Papers API.
2. Filters & ranks papers focused on LLM inference optimization & systems.
3. Optionally calls an OpenAI-compatible LLM API (DeepSeek / Gemini / OpenAI / Qwen)
   to perform strict quality curation and generate concise Chinese summaries;
   falls back gracefully to deterministic scoring + English/HF summaries if no API key is set.
4. Pushes a formatted Interactive Card to a Feishu group custom bot webhook.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import hmac
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

try:
    from zoneinfo import ZoneInfo

    CST = ZoneInfo("Asia/Shanghai")
except Exception:
    CST = datetime.timezone(datetime.timedelta(hours=8))

ARXIV_API = "https://export.arxiv.org/api/query"
HF_DAILY_API = "https://huggingface.co/api/daily_papers"
USER_AGENT = "DailyLLMInferencePapersAction/1.0 (GitHub Actions Academic Digest)"

LLM_KEYWORDS = [
    "llm", "large language model", "language model", "transformer",
    "vlm", "vision-language", "vision language", "multimodal",
    "autoregressive", "foundation model", "reasoning model",
    "diffusion language", "moe", "mixture of experts", "mixture-of-experts",
    "gpt", "llama", "qwen", "deepseek", "long-context", "long context",
]

SYSTEM_INFERENCE_KEYWORDS: list[tuple[str, float]] = [
    # Inference & serving
    ("inference", 3.0), ("serving", 4.5), ("decoding", 3.5), ("prefill", 4.5),
    ("kv cache", 5.0), ("kv-cache", 5.0), ("speculative decoding", 5.5),
    ("speculative", 3.0), ("draft model", 3.0), ("throughput", 3.0), ("latency", 3.0),
    ("ttft", 4.5), ("tpot", 4.5), ("batching", 4.0), ("pagedattention", 5.0),
    ("vllm", 5.0), ("sglang", 5.0), ("tensorrt", 4.0), ("disaggregated", 4.5),
    ("scheduling", 3.0), ("prefix caching", 4.5), ("prompt caching", 4.0),
    # Compression & acceleration
    ("quantization", 4.5), ("quantized", 3.5), ("fp8", 4.5), ("fp4", 4.5),
    ("int4", 4.0), ("int8", 3.5), ("low-bit", 4.0), ("mixed-precision", 3.5),
    ("pruning", 3.0), ("sparsity", 3.0), ("sparse attention", 5.0),
    ("linear attention", 4.0), ("token eviction", 4.5), ("token compression", 4.0),
    ("cache compression", 5.0), ("early exit", 3.0), ("model compression", 3.0),
    # Systems, kernels & hardware
    ("kernel", 4.0), ("triton", 4.5), ("cuda", 4.0), ("flashattention", 5.0),
    ("flash-attention", 5.0), ("compiler", 3.0), ("tensor parallel", 4.5),
    ("pipeline parallel", 4.0), ("expert parallel", 4.5), ("context parallel", 4.0),
    ("all-to-all", 4.0), ("communication", 2.0), ("offloading", 4.5),
    ("memory bandwidth", 4.5), ("memory-bound", 4.0), ("compute-bound", 3.5),
    ("accelerator", 3.0), ("hardware", 3.0), ("npu", 3.5), ("tpu", 3.0),
    ("gpu", 3.0), ("distributed", 2.0), ("system", 2.0), ("runtime", 3.0),
    ("engine", 3.0), ("speedup", 3.0), ("memory footprint", 4.0),
]

TAG_RULES: list[tuple[str, list[str]]] = [
    ("KV Cache", ["kv cache", "kv-cache", "cache compression", "token eviction", "prefix caching", "pagedattention"]),
    ("量化/低比特", ["quantization", "quantized", "fp8", "fp4", "int4", "int8", "low-bit", "mixed-precision"]),
    ("投机解码", ["speculative", "draft model", "medusa", "eagle"]),
    ("Serving/调度", ["serving", "vllm", "sglang", "disaggregated", "batching", "scheduling", "ttft", "tpot", "prefill"]),
    ("GPU Kernel/编译", ["kernel", "triton", "cuda", "flashattention", "flash-attention", "compiler"]),
    ("MoE/并行系统", ["moe", "mixture of experts", "mixture-of-experts", "tensor parallel", "expert parallel", "pipeline parallel", "all-to-all", "offloading"]),
    ("稀疏/高效注意力", ["sparse attention", "linear attention", "sparsity", "pruning", "token compression"]),
    ("硬件/加速器", ["hardware", "npu", "tpu", "accelerator", "asic", "memory bandwidth"]),
]

GITHUB_RE = re.compile(r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})")


def http_request(
    url: str,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 30,
    retries: int = 3,
) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, data=data, headers=req_headers, method="POST" if data is not None else "GET"
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            body_preview = ""
            try:
                body_preview = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code} for {url}: {body_preview}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise last_err
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
            raise
    raise last_err or RuntimeError(f"Request failed: {url}")


def normalize_arxiv_id(raw: str) -> str:
    m = ARXIV_ID_RE.search(raw or "")
    return m.group(1) if m else (raw or "").strip()


def parse_iso_dt(s: str) -> datetime.datetime | None:
    if not s:
        return None
    try:
        return datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None


def fetch_arxiv(max_results: int = 150) -> list[dict]:
    cats = " OR ".join([
        "cat:cs.CL", "cat:cs.LG", "cat:cs.DC",
        "cat:cs.AR", "cat:cs.AI", "cat:cs.PF",
    ])
    terms = " OR ".join([
        "all:inference", "all:serving", "all:quantization",
        "all:speculative", 'all:"kv cache"', "all:decoding",
        "all:kernel", "all:flashattention", "all:throughput",
        "all:latency", "all:pruning", "all:sparsity",
        "all:offloading", "all:parallelism", "all:prefill",
    ])
    params = urllib.parse.urlencode({
        "search_query": f"({cats}) AND ({terms})",
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    raw = http_request(f"{ARXIV_API}?{params}", timeout=35, retries=3)
    root = ET.fromstring(raw)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }
    papers: list[dict] = []
    for entry in root.findall("atom:entry", ns):
        aid = normalize_arxiv_id(entry.findtext("atom:id", "", ns))
        if not aid:
            continue
        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
        published = (entry.findtext("atom:published", "", ns) or "").strip()
        authors = [
            " ".join((a.findtext("atom:name", "", ns) or "").split())
            for a in entry.findall("atom:author", ns)
        ]
        categories = [
            c.attrib.get("term", "")
            for c in entry.findall("atom:category", ns)
            if c.attrib.get("term")
        ]
        comment = " ".join((entry.findtext("arxiv:comment", "", ns) or "").split())
        gh_match = GITHUB_RE.search(f"{summary} {comment}")
        papers.append({
            "arxiv_id": aid,
            "title": title,
            "abstract": summary,
            "authors": authors[:8],
            "author_count": len(authors),
            "categories": categories,
            "published": published,
            "comment": comment,
            "url": f"https://arxiv.org/abs/{aid}",
            "code_url": gh_match.group(0).rstrip(".,);") if gh_match else "",
            "hf_upvotes": 0,
            "organization": "",
            "ai_summary": "",
            "sources": ["arxiv"],
        })
    return papers


def fetch_hf_daily(dates: list[str]) -> list[dict]:
    results: dict[str, dict] = {}
    urls = [HF_DAILY_API] + [f"{HF_DAILY_API}?date={d}" for d in dates]
    for url in urls:
        try:
            raw = http_request(url, timeout=20, retries=2)
            items = json.loads(raw.decode("utf-8"))
        except Exception as e:
            print(f"[warn] HuggingFace fetch failed ({url}): {e}", file=sys.stderr)
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            p = item.get("paper") or {}
            aid = normalize_arxiv_id(p.get("id", ""))
            if not aid:
                continue
            authors = [a.get("name", "").strip() for a in (p.get("authors") or []) if a.get("name")]
            org = ""
            for container in (item.get("organization"), p.get("organization")):
                if isinstance(container, dict):
                    org = container.get("fullname") or container.get("name") or org
            summary = " ".join((p.get("summary") or item.get("summary") or "").split())
            gh = p.get("githubRepo") or ""
            if not gh:
                m = GITHUB_RE.search(summary)
                gh = m.group(0).rstrip(".,);") if m else ""
            upvotes = int(p.get("upvotes") or 0)
            if aid in results and results[aid]["hf_upvotes"] >= upvotes:
                continue
            results[aid] = {
                "arxiv_id": aid,
                "title": " ".join((p.get("title") or item.get("title") or "").split()),
                "abstract": summary,
                "authors": authors[:8],
                "author_count": len(authors),
                "categories": [],
                "published": p.get("publishedAt") or item.get("publishedAt") or "",
                "comment": "",
                "url": f"https://arxiv.org/abs/{aid}",
                "code_url": gh,
                "hf_upvotes": upvotes,
                "organization": org,
                "ai_summary": " ".join((p.get("ai_summary") or "").split()),
                "sources": ["huggingface"],
            }
    return list(results.values())


def infer_tags(title: str, abstract: str) -> list[str]:
    text = f"{title}\n{abstract}".lower()
    tags = [label for label, kws in TAG_RULES if any(kw in text for kw in kws)]
    return tags[:3] if tags else ["推理优化"]


def score_paper(paper: dict) -> tuple[float, list[str]]:
    title_l = paper["title"].lower()
    abs_l = paper["abstract"].lower()
    combined = f"{title_l}\n{abs_l}"

    has_llm = any(kw in combined for kw in LLM_KEYWORDS)
    score = 0.0
    matched: list[str] = []
    for kw, weight in SYSTEM_INFERENCE_KEYWORDS:
        in_title = kw in title_l
        in_abs = kw in abs_l
        if in_title or in_abs:
            matched.append(kw)
            score += weight * (3.0 if in_title else 1.0)

    if not matched:
        return 0.0, []
    if not has_llm:
        strong = {
            "kv cache", "kv-cache", "speculative decoding", "pagedattention",
            "vllm", "sglang", "flashattention", "prefill",
        }
        if not (set(matched) & strong):
            return 0.0, []

    if paper.get("hf_upvotes", 0) > 0:
        score += min(paper["hf_upvotes"] * 0.4, 20.0)
    if paper.get("code_url"):
        score += 3.0
    if paper.get("organization"):
        score += 3.0
    return round(score, 2), matched[:8]


def fetch_candidates(days: int, fallback_days: int, limit: int = 25) -> dict:
    now_cst = datetime.datetime.now(CST)
    yesterday_cst = (now_cst - datetime.timedelta(days=1)).date()
    hf_dates = [
        (now_cst - datetime.timedelta(days=d)).strftime("%Y-%m-%d")
        for d in range(1, fallback_days + 1)
    ]

    merged: dict[str, dict] = {}
    errors: list[str] = []

    try:
        for p in fetch_arxiv(max_results=150):
            merged[p["arxiv_id"]] = p
    except Exception as e:
        errors.append(f"arXiv: {e}")
        print(f"[warn] arXiv fetch failed: {e}", file=sys.stderr)

    try:
        for p in fetch_hf_daily(hf_dates):
            aid = p["arxiv_id"]
            if aid in merged:
                m = merged[aid]
                m["hf_upvotes"] = max(m["hf_upvotes"], p["hf_upvotes"])
                m["organization"] = m["organization"] or p["organization"]
                m["code_url"] = m["code_url"] or p["code_url"]
                m["ai_summary"] = m["ai_summary"] or p["ai_summary"]
                if "huggingface" not in m["sources"]:
                    m["sources"].append("huggingface")
            else:
                merged[aid] = p
    except Exception as e:
        errors.append(f"HuggingFace: {e}")
        print(f"[warn] HuggingFace fetch failed: {e}", file=sys.stderr)

    if not merged and errors:
        raise RuntimeError(f"All paper sources failed: {'; '.join(errors)}")

    primary_cutoff = now_cst - datetime.timedelta(days=days)
    fallback_cutoff = now_cst - datetime.timedelta(days=fallback_days)

    primary: list[dict] = []
    fallback: list[dict] = []
    for p in merged.values():
        dt = parse_iso_dt(p["published"])
        if dt is None:
            continue
        dt_cst = dt.astimezone(CST)
        if dt_cst < fallback_cutoff:
            continue
        score, matched = score_paper(p)
        if score <= 0:
            continue
        p["relevance_score"] = score
        p["matched_keywords"] = matched
        p["published_cst"] = dt_cst.strftime("%Y-%m-%d %H:%M CST")
        p["is_previous_day"] = dt_cst.date() == yesterday_cst
        if dt_cst >= primary_cutoff:
            primary.append(p)
        else:
            fallback.append(p)

    primary.sort(key=lambda x: (x["relevance_score"], x["hf_upvotes"], x["published"]), reverse=True)
    fallback.sort(key=lambda x: (x["relevance_score"], x["hf_upvotes"], x["published"]), reverse=True)

    if len(primary) >= 5:
        selected = primary[:limit]
        window_note = f"前一日及近 {days * 24} 小时最新论文（初筛命中 {len(primary)} 篇）"
    else:
        combined = primary + fallback
        selected = combined[:limit]
        window_note = (
            f"近 {days * 24} 小时命中 {len(primary)} 篇（可能受周末/节假日 arXiv 停更影响），"
            f"已自动回溯近 {fallback_days} 天补充候选（共 {len(combined)} 篇）"
        )

    return {
        "run_date": now_cst.strftime("%Y-%m-%d"),
        "target_date": yesterday_cst.strftime("%Y-%m-%d"),
        "window_note": window_note,
        "errors": errors,
        "total_fetched": len(merged),
        "candidates": selected,
    }


def curate_with_llm(candidate_bundle: dict, max_papers: int) -> dict | None:
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        return None

    base_url = (os.environ.get("LLM_BASE_URL") or "https://api.openai.com/v1").strip().rstrip("/")
    model = (os.environ.get("LLM_MODEL") or "gpt-4o-mini").strip()

    candidates = candidate_bundle["candidates"]
    if not candidates:
        return {
            "date": candidate_bundle["target_date"],
            "summary": f"{candidate_bundle['window_note']}，暂未检索到符合大模型推理优化与系统方向的新论文。",
            "papers": [],
            "curated_by": f"llm:{model}",
        }

    compact_candidates = [
        {
            "arxiv_id": c["arxiv_id"],
            "title": c["title"],
            "published_cst": c["published_cst"],
            "authors": c["authors"][:5],
            "organization": c["organization"],
            "hf_upvotes": c["hf_upvotes"],
            "code_url": c["code_url"],
            "matched_keywords": c["matched_keywords"],
            "abstract": c["abstract"][:1400],
        }
        for c in candidates[:25]
    ]

    system_prompt = (
        "你是大语言模型推理优化与 AI 系统领域（MLSys / OSDI / SOSP / ASPLOS / NeurIPS / ICML）资深研究员。"
        "你的任务是从候选论文中严格筛选出最高质量、与「大模型推理优化与系统」强相关的论文，并输出严格合法的 JSON。"
        "关注方向包括：KV Cache 压缩/管理/卸载、量化与低比特推理（FP8/FP4/INT4）、投机解码与并行解码、"
        "稀疏/线性注意力与长上下文推理加速、Serving 与调度系统（vLLM/SGLang/Prefill-Decode 分离/Continuous Batching）、"
        "MoE 与分布式并行（TP/EP/CP/All-to-All 通信优化）、GPU/NPU Kernel（CUDA/Triton/FlashAttention）与编译器/硬件协同优化。"
        "必须剔除与推理/系统无关的纯应用、纯评估基准、纯对齐微调或纯预训练算法论文。"
    )
    user_prompt = (
        f"目标日期：{candidate_bundle['target_date']}（{candidate_bundle['window_note']}）\n"
        f"请从以下候选论文中精选最多 {max_papers} 篇最高质量论文（若真正强相关高质量论文不足 {max_papers} 篇，宁缺毋滥），"
        "综合评估技术创新性、量化加速/显存收益、研究机构/作者影响力、开源代码及社区热度。\n\n"
        "严格返回如下 JSON 结构（不要包含任何 Markdown 代码块以外的解释文字）：\n"
        "{\n"
        '  "summary": "2-3句中文总览，概括今日精选论文数量及主要技术热点",\n'
        '  "papers": [\n'
        "    {\n"
        '      "arxiv_id": "原候选中的 arxiv_id",\n'
        '      "title_zh": "精准中文译题",\n'
        '      "authors_or_org": "主要机构（优先）或前两位作者等",\n'
        '      "tags": ["1-3个简短中文或英文技术标签，如 KV Cache、量化、Serving"],\n'
        '      "highlights": "2-3句中文精炼总结核心方法与摘要中提到的具体加速/显存/吞吐指标",\n'
        '      "why_read": "1句中文推荐理由（工程落地价值或学术突破点）"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"候选论文 JSON：\n{json.dumps(compact_candidates, ensure_ascii=False)}"
    )

    body = json.dumps({
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }).encode("utf-8")

    try:
        raw = http_request(
            f"{base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            timeout=90,
            retries=2,
        )
        resp = json.loads(raw.decode("utf-8"))
        content = resp["choices"][0]["message"]["content"].strip()
        # Strip optional ```json ... ``` wrapper
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        parsed = json.loads(content)
    except Exception as e:
        print(f"[warn] LLM curation failed ({model}), falling back to deterministic mode: {e}", file=sys.stderr)
        return None

    by_id = {c["arxiv_id"]: c for c in candidates}
    enriched_papers: list[dict] = []
    for item in (parsed.get("papers") or [])[:max_papers]:
        aid = normalize_arxiv_id(item.get("arxiv_id", ""))
        src = by_id.get(aid)
        if not src:
            continue
        enriched_papers.append({
            "arxiv_id": aid,
            "title": src["title"],
            "title_zh": (item.get("title_zh") or "").strip(),
            "url": src["url"],
            "published_cst": src["published_cst"],
            "authors_or_org": (item.get("authors_or_org") or src["organization"] or ", ".join(src["authors"][:3])).strip(),
            "tags": item.get("tags") or infer_tags(src["title"], src["abstract"]),
            "highlights": (item.get("highlights") or "").strip(),
            "why_read": (item.get("why_read") or "").strip(),
            "code_url": src["code_url"],
            "hf_upvotes": src["hf_upvotes"],
        })

    return {
        "date": candidate_bundle["target_date"],
        "summary": (parsed.get("summary") or f"{candidate_bundle['window_note']}，精选 {len(enriched_papers)} 篇高相关论文。").strip(),
        "papers": enriched_papers,
        "curated_by": f"llm:{model}",
    }


def curate_deterministic(candidate_bundle: dict, max_papers: int) -> dict:
    selected = candidate_bundle["candidates"][:max_papers]
    papers: list[dict] = []
    for c in selected:
        org_or_authors = c["organization"] or (
            ", ".join(c["authors"][:3]) + (" et al." if c["author_count"] > 3 else "")
        )
        raw_summary = c.get("ai_summary") or c["abstract"]
        if len(raw_summary) > 320:
            raw_summary = raw_summary[:317].rsplit(" ", 1)[0] + "..."
        signals = []
        if c["hf_upvotes"] > 0:
            signals.append(f"HF Upvotes {c['hf_upvotes']}")
        if c["code_url"]:
            signals.append("含开源代码")
        if c["organization"]:
            signals.append(c["organization"])
        signals.append(f"命中关键词：{', '.join(c['matched_keywords'][:4])}")

        papers.append({
            "arxiv_id": c["arxiv_id"],
            "title": c["title"],
            "title_zh": "",
            "url": c["url"],
            "published_cst": c["published_cst"],
            "authors_or_org": org_or_authors,
            "tags": infer_tags(c["title"], c["abstract"]),
            "highlights": raw_summary,
            "why_read": " · ".join(signals),
            "code_url": c["code_url"],
            "hf_upvotes": c["hf_upvotes"],
        })

    return {
        "date": candidate_bundle["target_date"],
        "summary": (
            f"{candidate_bundle['window_note']}，按推理优化与系统相关性、社区热度与开源信号自动精选 {len(papers)} 篇论文。"
            "（在 GitHub Secrets 中配置 `LLM_API_KEY` 可升级为中文精炼总结与深度筛选）"
        ),
        "papers": papers,
        "curated_by": "heuristic",
    }


def gen_feishu_sign(timestamp: str, secret: str) -> str:
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def build_feishu_card(digest: dict, keyword: str = "") -> dict:
    date_str = digest.get("date") or datetime.datetime.now(CST).strftime("%Y-%m-%d")
    header_title = f"大模型推理优化与系统论文日报 | {date_str}"
    if keyword and keyword not in header_title:
        header_title = f"[{keyword}] {header_title}"

    elements: list[dict] = []
    if digest.get("summary"):
        elements.append({"tag": "markdown", "content": digest["summary"]})
        elements.append({"tag": "hr"})

    papers = digest.get("papers") or []
    if not papers:
        elements.append({
            "tag": "markdown",
            "content": "前一日暂未监测到新的大模型推理优化与系统领域高相关论文（可能受 arXiv 周末/节假日停更影响）。",
        })
    else:
        for idx, p in enumerate(papers, start=1):
            lines = [f"**{idx}. [{p['title']}]({p['url']})**"]
            if p.get("title_zh") and p["title_zh"] != p["title"]:
                lines.append(f"*{p['title_zh']}*")

            meta: list[str] = []
            if p.get("tags"):
                meta.append(" · ".join(f"`{t}`" for t in p["tags"][:4]))
            if p.get("authors_or_org"):
                meta.append(f"作者/机构：{p['authors_or_org']}")
            if p.get("hf_upvotes", 0) > 0:
                meta.append(f"HF 🔥{p['hf_upvotes']}")
            if p.get("code_url"):
                meta.append(f"[GitHub]({p['code_url']})")
            if meta:
                lines.append(" | ".join(meta))

            if p.get("highlights"):
                lines.append(f"**核心亮点**：{p['highlights']}")
            if p.get("why_read"):
                lines.append(f"**推荐理由**：{p['why_read']}")

            elements.append({"tag": "markdown", "content": "\n".join(lines)})
            if idx < len(papers):
                elements.append({"tag": "hr"})

    elements.append({
        "tag": "note",
        "elements": [{
            "tag": "plain_text",
            "content": "来源：arXiv & HuggingFace Daily Papers · GitHub Actions 每日 10:00 (CST) 自动推送",
        }],
    })

    return {
        "config": {"wide_screen_mode": True, "enable_forward": True},
        "header": {
            "template": "blue",
            "title": {"tag": "plain_text", "content": header_title},
        },
        "elements": elements,
    }


def render_markdown(digest: dict) -> str:
    lines = [
        f"# 大模型推理优化与系统论文日报 ({digest.get('date', '')})",
        "",
        digest.get("summary", ""),
        "",
    ]
    for idx, p in enumerate(digest.get("papers") or [], start=1):
        lines.append(f"## {idx}. [{p['title']}]({p['url']})")
        if p.get("title_zh"):
            lines.append(f"**中文标题**：{p['title_zh']}")
        tags_str = ", ".join(p.get("tags") or [])
        lines.append(f"- **标签**：{tags_str} | **作者/机构**：{p.get('authors_or_org', '')}")
        if p.get("code_url"):
            lines.append(f"- **代码**：{p['code_url']}")
        lines.append(f"- **核心亮点**：{p.get('highlights', '')}")
        lines.append(f"- **推荐理由**：{p.get('why_read', '')}")
        lines.append("")
    return "\n".join(lines)


def push_to_feishu(card: dict, webhook_url: str, secret: str = "") -> dict:
    payload: dict = {"msg_type": "interactive", "card": card}
    if secret:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = gen_feishu_sign(ts, secret)

    raw = http_request(
        webhook_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        timeout=20,
        retries=2,
    )
    res = json.loads(raw.decode("utf-8", "replace"))
    code = res.get("code", res.get("StatusCode", -1))
    if code != 0:
        raise RuntimeError(f"Feishu webhook returned error: {res}")
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily LLM Inference & Systems Papers -> Feishu")
    parser.add_argument("--days", type=int, default=2, help="Primary lookback window in days (default: 2).")
    parser.add_argument("--fallback-days", type=int, default=4, help="Fallback lookback days for weekends/holidays.")
    parser.add_argument("--max-papers", type=int, default=6, help="Number of papers to include (default: 6).")
    parser.add_argument("--output-dir", default="output", help="Directory to write digest artifacts.")
    parser.add_argument("--dry-run", action="store_true", help="Generate outputs without sending to Feishu.")
    args = parser.parse_args()

    print(f"[info] Fetching papers (days={args.days}, fallback_days={args.fallback_days})...")
    bundle = fetch_candidates(days=args.days, fallback_days=args.fallback_days, limit=25)
    print(
        f"[info] Fetched {bundle['total_fetched']} raw papers, "
        f"{len(bundle['candidates'])} relevant candidates ({bundle['window_note']})"
    )

    digest = curate_with_llm(bundle, max_papers=args.max_papers) or curate_deterministic(
        bundle, max_papers=args.max_papers
    )
    print(f"[info] Curated {len(digest['papers'])} papers via {digest['curated_by']}")

    keyword = os.environ.get("FEISHU_KEYWORD", "").strip()
    card = build_feishu_card(digest, keyword=keyword)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "digest.json"), "w", encoding="utf-8") as f:
        json.dump(digest, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "digest.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(digest))
    with open(os.path.join(args.output_dir, "feishu_card.json"), "w", encoding="utf-8") as f:
        json.dump({"msg_type": "interactive", "card": card}, f, ensure_ascii=False, indent=2)

    if args.dry_run:
        print("[info] Dry-run enabled; skipping Feishu push.")
        return 0

    webhook_url = os.environ.get("FEISHU_WEBHOOK_URL", "").strip()
    secret = os.environ.get("FEISHU_SECRET", "").strip()
    if not webhook_url:
        print("[error] FEISHU_WEBHOOK_URL is not set. Add it to GitHub Repository Secrets.", file=sys.stderr)
        return 2

    res = push_to_feishu(card, webhook_url=webhook_url, secret=secret)
    print(f"[info] Pushed to Feishu successfully: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
