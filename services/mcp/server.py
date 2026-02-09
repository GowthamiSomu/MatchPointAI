"""
MCP Server Implementation

What: Python MCP server exposing MatchPoint AI agents
Why: Enables external agents to access our tennis analytics
How: Uses Python MCP SDK to handle protocol and tool execution

Production Features:
- Tool registration and discovery
- Schema validation
- Error handling
- Logging

Usage:
    python -m services.mcp.server

Or as a module for integration with MCP clients.
"""

import asyncio
import json
from typing import Any, Dict, Optional
from contextlib import asynccontextmanager

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from services.mcp.tools import (
    MCPTools,
    QueryAnalysisInput,
    DataRetrievalInput,
    TacticalAnalysisInput,
    CoachingAdviceInput
)
from shared.logging import get_logger

logger = get_logger(__name__)


class MatchPointMCPServer:
    """
    MatchPoint AI MCP Server
    
    What: MCP protocol server for tennis analytics agents
    Why: Provides standardized interface for external agents
    How: Implements MCP server with tool handlers
    
    Architecture:
    - Server handles MCP protocol
    - Tools module handles agent execution
    - Clean separation of transport and business logic
    """
    
    def __init__(self):
        """Initialize MCP server."""
        self.server = Server("matchpoint-ai")
        self.tools_handler = MCPTools()
        
        # Register tool handlers
        self._register_tools()
        
        logger.info("MatchPoint MCP Server initialized")
    
    def _register_tools(self):
        """
        Register all MCP tools.
        
        What: Defines available tools for external agents
        Why: Tool registration is required for MCP discovery
        How: Maps tool names to handlers with schemas
        """
        
        # Tool 1: Complete Tennis Analysis
        @self.server.list_tools()
        async def list_tools() -> list[Tool]:
            """List all available tools."""
            return [
                Tool(
                    name="query_tennis_analysis",
                    description="Complete multi-agent tennis analysis (tactical + coaching)",
                    inputSchema=QueryAnalysisInput.model_json_schema()
                ),
                Tool(
                    name="retrieve_tennis_data",
                    description="Retrieve tennis data from vector store with hybrid search",
                    inputSchema=DataRetrievalInput.model_json_schema()
                ),
                Tool(
                    name="analyze_tactics",
                    description="Generate tactical tennis analysis using analyst agent",
                    inputSchema=TacticalAnalysisInput.model_json_schema()
                ),
                Tool(
                    name="provide_coaching",
                    description="Provide tennis coaching advice using coach agent",
                    inputSchema=CoachingAdviceInput.model_json_schema()
                ),
                Tool(
                    name="get_capabilities",
                    description="Discover available agent capabilities and data sources",
                    inputSchema={}
                )
            ]
        
        @self.server.call_tool()
        async def call_tool(name: str, arguments: Dict[str, Any]) -> list[TextContent]:
            """
            Execute a tool.
            
            What: Routes tool calls to appropriate handlers
            Why: MCP protocol requires unified call_tool interface
            How: Validates input, executes handler, returns result
            
            Args:
                name: Tool name
                arguments: Tool arguments (validated against schema)
            
            Returns:
                Tool execution result
            """
            logger.info("MCP tool called", tool=name, arguments=arguments)
            
            try:
                # Route to appropriate tool handler
                if name == "query_tennis_analysis":
                    input_data = QueryAnalysisInput(**arguments)
                    result = self.tools_handler.query_tennis_analysis(input_data)
                    response = result.model_dump_json(indent=2)
                
                elif name == "retrieve_tennis_data":
                    input_data = DataRetrievalInput(**arguments)
                    result = self.tools_handler.retrieve_tennis_data(input_data)
                    response = result.model_dump_json(indent=2)
                
                elif name == "analyze_tactics":
                    input_data = TacticalAnalysisInput(**arguments)
                    result = self.tools_handler.analyze_tactics(input_data)
                    response = result.model_dump_json(indent=2)
                
                elif name == "provide_coaching":
                    input_data = CoachingAdviceInput(**arguments)
                    result = self.tools_handler.provide_coaching(input_data)
                    response = result.model_dump_json(indent=2)
                
                elif name == "get_capabilities":
                    result = self.tools_handler.get_capabilities()
                    response = json.dumps(result, indent=2)
                
                else:
                    raise ValueError(f"Unknown tool: {name}")
                
                logger.info("Tool execution successful", tool=name)
                
                return [TextContent(type="text", text=response)]
            
            except Exception as e:
                logger.error("Tool execution failed", tool=name, error=str(e))
                error_response = {
                    "error": str(e),
                    "tool": name,
                    "arguments": arguments
                }
                return [TextContent(type="text", text=json.dumps(error_response, indent=2))]
    
    async def run(self):
        """
        Run MCP server.
        
        What: Starts server and handles stdio communication
        Why: MCP uses stdio for transport
        How: Async loop handling MCP protocol messages
        """
        logger.info("Starting MatchPoint MCP Server")
        
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                self.server.create_initialization_options()
            )


# =============================================================================
# Server Entry Point
# =============================================================================

async def main():
    """
    Main entry point for MCP server.
    
    Usage:
        python -m services.mcp.server
    
    Or import and integrate with other MCP clients.
    """
    server = MatchPointMCPServer()
    await server.run()


if __name__ == "__main__":
    asyncio.run(main())
