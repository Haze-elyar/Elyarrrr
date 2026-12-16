#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MinerU MCP Server（本地离线版）
================================

把本机安装的 MinerU 4.x（mineru-kit CLI）包装成一个标准 MCP Server，
通过 stdio 与任意 MCP 客户端（Claude Desktop / Cursor / VS Code / Cherry Studio /
自研 Agent）通信，让模型可以把 PDF、扫描件、Word、PPT、Excel、图片直接解析成
AI 友好的 Markdown，并按页/按需继续阅读。

暴露的工具（tools）：
  parse_document   解析单个文件（PDF/图片/Office…），结果落到本地文档库
  parse_folder     批量解析一个目录
  read_markdown    按字符区间继续阅读已解析文档（分页读取，避免一次性塞满上下文）
  search_library   在本地文档库的 Markdown 里做关键词检索，返回命中片段
  list_documents   列出文档库里已解析的文档
  delete_document  删除文档库里的一份解析结果

运行方式（由 MCP 客户端拉起，一般不需要手动执行）：
  D:\\mineru-mcp\\env\\Scripts\\python.exe server.py
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

try:  # mcp >= 2.0 把 FastMCP 更名为 MCPServer
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # mcp 1.x 兼容
    from mcp.server.fastmcp import FastMCP as _MCPServer

# --------------------------------------------------------------------------- #
# 配置：全部可用环境变量覆盖，方便换机器 / 换盘符
# --------------------------------------------------------------------------- #
MCP_HOME = Path(os.environ.get("MINERU_MCP_HOME", r"D:\mineru-mcp"))
LIBRARY = Path(os.environ.get("MINERU_MCP_LIBRARY", str(MCP_HOME / "library")))
CLI = os.environ.get("MINERU_MCP_CLI", str(MCP_HOME / "env" / "Scripts" / "mineru-kit.exe"))
DEFAULT_TIER = os.environ.get("MINERU_MCP_TIER", "basic")
PARSE_TIMEOUT = int(os.environ.get("MINERU_MCP_TIMEOUT", "1800"))  # 秒
PREVIEW_CHARS = int(os.environ.get("MINERU_MCP_PREVIEW", "6000"))

LIBRARY.mkdir(parents=True, exist_ok=True)

mcp = _MCPServer("mineru-local", instructions="本地 MinerU 文档解析：把 PDF/扫描件/Office 文件转成 Markdown，并可分段续读、跨文档检索。")


# --------------------------------------------------------------------------- #
# 内部工具函数
# --------------------------------------------------------------------------- #
def _slug(name: str) -> str:
    """把文件名转成安全的目录名。"""
    stem = re.sub(r"\.[^.]+$", "", name)
    stem = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", stem).strip("._")
    return (stem or "doc")[:60]


def _run(cmd: list[str], cwd: Path, log_path: Path, timeout: int) -> tuple[int, str]:
    """执行 mineru-kit 子进程，日志落盘，避免超长输出撑爆上下文。"""
    env = dict(os.environ)
    env.setdefault("MINERU_MODEL_SOURCE", "modelscope")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    started = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        out, code = (proc.stdout or "") + (proc.stderr or ""), proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = f"[timeout after {timeout}s]\n{exc.stdout or ''}\n{exc.stderr or ''}"
        code = -9
    log_path.write_text(out, encoding="utf-8", errors="replace")
    return code, out


def _tail(text: str, n: int = 1500) -> str:
    return text[-n:] if len(text) > n else text


def _doc_dir(doc_id: str) -> Path:
    d = LIBRARY / doc_id
    if not d.is_dir():
        raise ValueError(f"文档不存在：{doc_id}。可先调用 list_documents 查看已有文档。")
    return d


def _meta(doc_id: str) -> dict:
    p = LIBRARY / doc_id / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


_DATA_URI = re.compile(r"!\[([^\]]*)\]\(data:image/([A-Za-z0-9.+-]+);base64,([A-Za-z0-9+/=\s]+)\)")


def _strip_base64_images(md: str, work: Path) -> tuple[str, int]:
    """MinerU 默认把图片以 base64 内联进 Markdown，几页就能撑到几 MB。
    这里把内联图片落盘成文件，正文只留相对路径引用，保证返回给模型的文本干净。"""
    img_dir = work / "images"
    counter = {"n": 0}

    def repl(m: re.Match) -> str:
        counter["n"] += 1
        alt = (m.group(1) or "image").strip()
        ext = (m.group(2) or "png").lower().replace("jpeg", "jpg")
        name = f"img_{counter['n']:03d}.{ext}"
        try:
            img_dir.mkdir(parents=True, exist_ok=True)
            (img_dir / name).write_bytes(base64.b64decode(m.group(3)))
        except Exception:
            return f"![{alt}](images/{name})"
        return f"![{alt}](images/{name})"

    return _DATA_URI.sub(repl, md), counter["n"]


# --------------------------------------------------------------------------- #
# 工具 1：解析单个文件
# --------------------------------------------------------------------------- #
@mcp.tool()
def parse_document(
    file_path: str,
    tier: str = "",
    pages: str = "all",
    ocr_mode: str = "auto",
    image_analysis: bool = True,
    timeout: int = 0,
) -> str:
    """用本地 MinerU 把文档解析成 Markdown，并保存到本地文档库。

    适用于：PDF（含扫描件）、图片（png/jpg…）、Word、PPT、Excel、HTML、EPUB 等。
    解析结果会写到文档库，返回 doc_id 与 Markdown 内容（超长时只返回开头部分，
    可再用 read_markdown 继续读）。

    Args:
        file_path: 待解析文件的绝对路径，例如 "D:\\\\docs\\\\论文.pdf"。
        tier: 解析档位。standard=版面+公式+VLM（推荐，最准）；basic=轻量识别；
            flash=原生文档/文字版 PDF 的极速模式（不加载大模型）。留空用默认档位。
        pages: 页码范围，"all" 表示整份；也可写 "1-5,8" 只解析前 5 页和第 8 页。
        ocr_mode: OCR 模式：auto（自动判断）/ txt（只取文字层，最快）/ ocr（强制识别）。
        image_analysis: 是否让 VLM 分析图表/图片内容，默认开启。
        timeout: 单个文件的解析超时秒数，0 表示用默认值（1800 秒）。
    """
    src = Path(file_path).expanduser()
    if not src.exists():
        # Windows 下常见：路径里有中文/空格被转义，或盘符写错
        raise ValueError(f"文件不存在：{src}")
    if not src.is_file():
        raise ValueError(f"不是文件：{src}（批量请用 parse_folder）")

    tier = (tier or DEFAULT_TIER).strip().lower()
    doc_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{_slug(src.name)}-{uuid.uuid4().hex[:4]}"
    work = LIBRARY / doc_id
    work.mkdir(parents=True, exist_ok=True)

    out_md = work / "full.md"
    cmd = [CLI, "parse", str(src), "-o", str(out_md), "--tier", tier]
    if src.suffix.lower() == ".pdf":  # --pages 只对 PDF 有效，图片/Office 传了会报错
        cmd += ["--pages", pages]
    if ocr_mode and ocr_mode != "auto":
        cmd += ["--ocr-mode", ocr_mode]
    if not image_analysis:
        cmd.append("--disable-image-analysis")

    code, out = _run(cmd, cwd=work, log_path=work / "parse.log", timeout=timeout or PARSE_TIMEOUT)
    degraded = None

    # 某些老 CPU（无 AVX2）加载不了 llama.cpp 的 CPU 后端，standard/advanced 会在 VLM 阶段失败。
    # 这时自动退到 basic（纯 ONNX 小模型），保证"至少能解析出来"，并在结果里说明原因。
    if (code != 0 or not out_md.is_file()) and tier in {"standard", "advanced"}:
        marker = ("Packaged CPU backend is unavailable", "llama.cpp", "backend is not supported")
        if any(m in out for m in marker):
            retry = [c for c in cmd]
            retry[retry.index("--tier") + 1] = "basic"
            code, out = _run(retry, cwd=work, log_path=work / "parse.log", timeout=timeout or PARSE_TIMEOUT)
            if code == 0 and out_md.is_file():
                degraded = "standard 档的 VLM 引擎在本机不可用（CPU 指令集不支持 llama.cpp 后端），已自动降级为 basic 档纯 ONNX 解析。"

    if code != 0 or not out_md.is_file():
        shutil.rmtree(work, ignore_errors=True)
        return json.dumps(
            {
                "ok": False,
                "error": f"mineru-kit 退出码 {code}",
                "cli": CLI,
                "hint": "检查 mineru-kit 是否可执行、模型是否已下载（mineru-kit models verify --tier basic）。",
                "log_tail": _tail(out),
            },
            ensure_ascii=False,
            indent=2,
        )

    if degraded:
        tier = f"{tier}(降级为 basic)"
    md = out_md.read_text(encoding="utf-8", errors="replace")
    md, inline_images = _strip_base64_images(md, work)
    out_md.write_text(md, encoding="utf-8")  # 回写清洗后的版本，供 read_markdown 使用
    images = sorted(str(p.relative_to(work)) for p in work.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    meta = {
        "doc_id": doc_id,
        "source": str(src),
        "source_size_mb": round(src.stat().st_size / 1048576, 2),
        "tier": tier,
        "pages": pages,
        "chars": len(md),
        "images": len(images),
        "markdown": str(out_md),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (work / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    body = md if len(md) <= PREVIEW_CHARS else md[:PREVIEW_CHARS]
    return json.dumps(
        {
            "ok": True,
            "doc_id": doc_id,
            "notice": degraded,
            "meta": meta,
            "markdown_preview": body,
            "truncated": len(md) > PREVIEW_CHARS,
            "next": (
                f"内容较长（{len(md)} 字符），已截断。继续阅读请调用 "
                f"read_markdown(doc_id='{doc_id}', offset={PREVIEW_CHARS})。"
                if len(md) > PREVIEW_CHARS
                else "解析结果已完整返回。"
            ),
        },
        ensure_ascii=False,
        indent=2,
    )


# --------------------------------------------------------------------------- #
# 工具 2：批量解析目录
# --------------------------------------------------------------------------- #
@mcp.tool()
def parse_folder(folder_path: str, tier: str = "", pattern: str = "*.pdf", timeout: int = 0) -> str:
    """批量解析一个目录下的同类文件，逐个存入文档库。

    Args:
        folder_path: 目录绝对路径。
        tier: 解析档位，留空用默认档位。
        pattern: 文件通配符，默认 "*.pdf"；也可 "*.docx"、"*.png" 等。
        timeout: 单个文件超时秒数，0 表示默认。
    """
    folder = Path(folder_path).expanduser()
    if not folder.is_dir():
        raise ValueError(f"目录不存在：{folder}")
    files = sorted(p for p in folder.glob(pattern) if p.is_file())
    if not files:
        return json.dumps({"ok": False, "error": f"目录下没有匹配 {pattern} 的文件：{folder}"}, ensure_ascii=False)

    results = []
    for f in files:
        try:
            raw = json.loads(parse_document(str(f), tier=tier, timeout=timeout))
            results.append({"file": f.name, "ok": raw.get("ok"), "doc_id": raw.get("doc_id"), "chars": (raw.get("meta") or {}).get("chars")})
        except Exception as exc:  # 单个失败不影响整体
            results.append({"file": f.name, "ok": False, "error": str(exc)})

    ok = sum(1 for r in results if r["ok"])
    return json.dumps({"ok": True, "total": len(results), "succeeded": ok, "items": results}, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# 工具 3：分段阅读
# --------------------------------------------------------------------------- #
@mcp.tool()
def read_markdown(doc_id: str, offset: int = 0, limit: int = 8000) -> str:
    """按字符区间读取已解析文档的 Markdown，用于长文档的"精准续读"。

    Args:
        doc_id: parse_document 返回的 doc_id。
        offset: 起始字符位置，默认 0。
        limit: 本次读取的最大字符数，默认 8000。
    """
    md_path = _doc_dir(doc_id) / "full.md"
    if not md_path.is_file():
        raise ValueError(f"{doc_id} 没有 Markdown 输出")
    md = md_path.read_text(encoding="utf-8", errors="replace")
    offset = max(0, min(offset, len(md)))
    chunk = md[offset : offset + limit]
    end = offset + len(chunk)
    return json.dumps(
        {
            "doc_id": doc_id,
            "total_chars": len(md),
            "offset": offset,
            "end": end,
            "has_more": end < len(md),
            "next_offset": end if end < len(md) else None,
            "content": chunk,
        },
        ensure_ascii=False,
        indent=2,
    )


# --------------------------------------------------------------------------- #
# 工具 4：跨文档检索
# --------------------------------------------------------------------------- #
@mcp.tool()
def search_library(query: str, top_k: int = 5, context: int = 200) -> str:
    """在本地文档库所有已解析 Markdown 中做关键词检索，返回命中位置与上下文。

    Args:
        query: 关键词或短语（不区分大小写）。
        top_k: 最多返回多少条命中，默认 5。
        context: 每条命中前后各保留多少字符，默认 200。
    """
    q = query.strip()
    if not q:
        raise ValueError("query 不能为空")
    hits = []
    for md_path in sorted(LIBRARY.glob("*/full.md")):
        doc_id = md_path.parent.name
        md = md_path.read_text(encoding="utf-8", errors="replace")
        for m in re.finditer(re.escape(q), md, flags=re.IGNORECASE):
            s, e = max(0, m.start() - context), min(len(md), m.end() + context)
            hits.append({"doc_id": doc_id, "position": m.start(), "snippet": md[s:e].replace("\n", " ")})
            if len(hits) >= top_k:
                break
        if len(hits) >= top_k:
            break
    return json.dumps(
        {"ok": True, "query": q, "count": len(hits), "hits": hits, "hint": "可用 read_markdown(doc_id, offset=position) 读取命中处全文。"},
        ensure_ascii=False,
        indent=2,
    )


# --------------------------------------------------------------------------- #
# 工具 5：列出 / 删除
# --------------------------------------------------------------------------- #
@mcp.tool()
def list_documents(limit: int = 20) -> str:
    """列出文档库中已解析的文档（按时间倒序）。

    Args:
        limit: 最多返回条数，默认 20。
    """
    items = []
    for d in sorted(LIBRARY.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or not (d / "full.md").is_file():
            continue
        meta = _meta(d.name)
        items.append(
            {
                "doc_id": d.name,
                "source": meta.get("source"),
                "tier": meta.get("tier"),
                "chars": meta.get("chars"),
                "images": meta.get("images"),
                "created_at": meta.get("created_at"),
            }
        )
        if len(items) >= limit:
            break
    return json.dumps({"ok": True, "count": len(items), "documents": items}, ensure_ascii=False, indent=2)


@mcp.tool()
def delete_document(doc_id: str) -> str:
    """删除文档库里的一份解析结果（只删库内副本，不动原始文件）。

    Args:
        doc_id: 要删除的 doc_id。
    """
    d = _doc_dir(doc_id)
    shutil.rmtree(d, ignore_errors=True)
    return json.dumps({"ok": True, "deleted": doc_id}, ensure_ascii=False)


if __name__ == "__main__":
    # 默认 stdio，被 MCP 客户端拉起；需要 HTTP 调试时：python server.py --http
    if "--http" in sys.argv:
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
