#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""端到端测试：解析 → 分段续读 → 检索 → 列表，全流程走 MCP 协议。"""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
PY = os.environ.get("MINERU_MCP_PYTHON", r"D:\mineru-mcp\env\Scripts\python.exe")
FILE = sys.argv[1] if len(sys.argv) > 1 else r"D:\19-AI智能结算系统实现流程_v2.pdf"


async def main() -> None:
    params = StdioServerParameters(
        command=PY,
        args=[str(HERE / "server.py")],
        env={**os.environ, "MINERU_HOME": r"D:\mineru-mcp\mineru_home", "PYTHONIOENCODING": "utf-8"},
    )
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            print("[1] 解析：", FILE)
            res = await s.call_tool("parse_document", {"file_path": FILE, "pages": "1-2"})
            p = json.loads(res.content[0].text)
            if not p.get("ok"):
                print("    FAIL", p)
                return
            print(f"    doc_id={p['doc_id']} chars={p['meta']['chars']} images={p['meta']['images']}")
            print(f"    tier={p['meta']['tier']} notice={p.get('notice')}")
            print(f"    返回体大小={len(res.content[0].text):,} 字符  truncated={p['truncated']}")
            print("    正文开头 200 字：", p["markdown_preview"][:200].replace("\n", " "))

            print("[2] 分段续读 offset=100")
            r2 = await s.call_tool("read_markdown", {"doc_id": p["doc_id"], "offset": 100, "limit": 200})
            d2 = json.loads(r2.content[0].text)
            print(f"    total={d2['total_chars']} has_more={d2['has_more']} next={d2['next_offset']}")

            print("[3] 跨文档检索 '结算'")
            r3 = await s.call_tool("search_library", {"query": "结算", "top_k": 3})
            d3 = json.loads(r3.content[0].text)
            for h in d3["hits"]:
                print(f"    {h['doc_id']} @{h['position']}: {h['snippet'][:80]}")

            print("[4] 文档列表")
            r4 = await s.call_tool("list_documents", {"limit": 5})
            print("   ", json.loads(r4.content[0].text))


if __name__ == "__main__":
    asyncio.run(main())
