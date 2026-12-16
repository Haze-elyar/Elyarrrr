#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MCP 客户端自测脚本：不用任何 GUI，直接以 stdio 方式连接 server.py，
按真实 MCP 协议握手、列工具、调工具，用来确认服务端确实能用。

用法：
  D:\\mineru-mcp\\env\\Scripts\\python.exe test_mcp.py                # 只做握手 + list_documents
  D:\\mineru-mcp\\env\\Scripts\\python.exe test_mcp.py <文件绝对路径>   # 额外跑一次真实解析
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HERE = Path(__file__).resolve().parent
PY = os.environ.get("MINERU_MCP_PYTHON", r"D:\mineru-mcp\env\Scripts\python.exe")


async def main(target: str | None) -> None:
    params = StdioServerParameters(
        command=PY,
        args=[str(HERE / "server.py")],
        env={
            **os.environ,
            "MINERU_HOME": r"D:\mineru-mcp\mineru_home",
            "MINERU_MODEL_SOURCE": "modelscope",
            "PYTHONIOENCODING": "utf-8",
        },
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            info = getattr(init, "server_info", None) or getattr(init, "serverInfo", None)
            print(f"[OK] 握手成功：{info.name} v{getattr(info, 'version', '') or '-'}")

            tools = await session.list_tools()
            print(f"[OK] 工具 {len(tools.tools)} 个：" + ", ".join(t.name for t in tools.tools))

            res = await session.call_tool("list_documents", {"limit": 5})
            print("[OK] list_documents ->", res.content[0].text[:300])

            if target:
                print(f"\n[...] 开始解析：{target}（CPU 模式，可能要几分钟）")
                res = await session.call_tool(
                    "parse_document", {"file_path": target, "tier": "standard", "pages": "1-2"}
                )
                payload = json.loads(res.content[0].text)
                if payload.get("ok"):
                    meta = payload["meta"]
                    print(f"[OK] 解析成功 doc_id={meta['doc_id']} 字符数={meta['chars']} 图片={meta['images']}")
                    print("---- Markdown 开头 ----")
                    print(payload["markdown_preview"][:1200])
                else:
                    print("[FAIL] 解析失败：", payload)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else None))
