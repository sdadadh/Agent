import json
from typing import Optional

from app.mcp_client.client import MCPClient
from app.agent.tool.registry import TOOL_DEFINITIONS as LOCAL_TOOL_DEFINITIONS
from app.agent.tool.registry import execute_tool as local_execute_tool


class ToolManager:
    """聚合本地工具和MCP工具,提供统一的工具定义和调度接口"""

    def __init__(
        self,
        user_mcp:bool = False,
        mcp_server_url:str = "",
        allowed_tools:Optional[set] = None,
    ):
        self._mcp_client = None
        self._tool_source:dict[str,str] = {}
        self._tool_defs:list[dict] = []

        if user_mcp and mcp_server_url:
            self._init_cmp(mcp_server_url)
        else:
            self._init_local()

        if allowed_tools is not None:
            self._filter_tools(allowed_tools)

    def _init_local(self):
        """只加载本地工具"""
        self._tool_defs = list(LOCAL_TOOL_DEFINITIONS)
        for td in self._tool_defs:
            self._tool_source[td["function"]["name"]] = "local"

    def _init_cmp(self,server_url:str):
        """连接MCP Server 加载工具,失败时降级到本地工具"""
        try:
            self._mcp_client = MCPClient(server_url)
            mcp_tools = self._mcp_client.content()
            print(f"[MCP] 已连接{server_url},发现{len(mcp_tools)}个工具")

            # 标记工具来源为mcp
            for td in mcp_tools:
                name = td["function"]["name"]
                self._tool_source[name] = "mcp"
            self._tool_defs = list(mcp_tools)

            # 补充本地工具
            for td in LOCAL_TOOL_DEFINITIONS:
                name = td["function"]["name"]
                if name in self._tool_source:
                    self._tool_defs.append(td)
                    self._tool_source[name] = "local"

        except Exception as e:
            print(f"[MCP]连接失败({e}),降级使用本地工具")
            if self._mcp_client:
                self._mcp_client.close()
                self._mcp_client = None
            self._init_local()

    def execute_tool(self,name:str,arguments:dict) -> str:
        """根据工具来源分发调用"""
        source = self._tool_source.get(name)

        if source == "mcp" and self._mcp_client:
            return self._mcp_client.call_tool(name,arguments)

        if source == "local":
            return local_execute_tool(name,arguments)

        return json.dumps({"error":f"未知工具:{name}"},ensure_ascii=False)

    @property
    def tool_definitions(self) -> list[dict]:
        """查看工具列表"""
        return self._tool_defs

    def close(self) -> None:
        """清理MCP连接"""
        self._mcp_client.close()
        self._mcp_client = None