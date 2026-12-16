#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""HTTP 模式实跑：连 http://127.0.0.1:8000/mcp，走一遍 解析 → 续读 → 检索。"""
import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = "http://127.0.0.1:8000/mcp"
PDF = r"D:\19-AI智能结算系统实现流程_v2.pdf"


async def main() -> None:
    async with streamable_http_client(URL) as streams:
        r, w = streams[0], streams[1]
        async with ClientSession(r, w) as s:
            info = await s.initialize()
            print("server:", info.server_info.name)
            tools = await s.list_tools()
            print("tools :", ", ".join(t.name for t in tools.tools))

            print(f"\n[1] parse_document({PDF}, pages=3-5)")
            res = await s.call_tool("parse_document", {"file_path": PDF, "pages": "3-5"})
            p = json.loads(res.content[0].text)
            print(f"    ok={p['ok']} doc_id={p['doc_id']} chars={p['meta']['chars']} imgs={p['meta']['images']}")
            print("    ---- 正文前 500 字 ----")
            print("   ", p["markdown_preview"][:500].replace("\n", "\n    "))

            print(f"\n[2] read_markdown(doc_id, offset=500, limit=300)")
            d2 = json.loads((await s.call_tool(
                "read_markdown", {"doc_id": p["doc_id"], "offset": 500, "limit": 300})).content[0].text)
            print(f"    total={d2['total_chars']} has_more={d2['has_more']}")
            print("   ", d2["content"][:300].replace("\n", " "))

            print("\n[3] search_library('MongoDB')")
            d3 = json.loads((await s.call_tool("search_library", {"query": "MongoDB", "top_k": 2})).content[0].text)
            print(f"    命中 {d3['count']} 条")
            for h in d3["hits"]:
                print(f"    @{h['position']}: {h['snippet'][:110]}")


if __name__ == "__main__":
    asyncio.run(main())
