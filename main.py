"""
AstrBot RAG 知识库插件 - 喵~_rag
通过 WebSocket 连接 喵~_rag 服务，实现：
1. 原始消息自动入库（原始文件库）
2. LLM 请求拦截 + RAG 上下文注入
3. Agent 工具注册（模型自主查库）
4. 历史消息总结入库（长记忆保存库）
5. 项目管理入库（项目库）
6. 管理指令（rag_status / rag_summary / rag_project）
"""

import json
import uuid
import asyncio
import platform
import subprocess
import os
import re
import zipfile
import tarfile
import shutil
import tempfile
from datetime import datetime, timedelta
from typing import Optional, Any

import aiohttp
import ssl
from pydantic import Field
from pydantic.dataclasses import dataclass

from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register
from astrbot.api import logger, AstrBotConfig

try:
    from astrbot.core.agent.run_context import ContextWrapper
    from astrbot.core.agent.tool import FunctionTool, ToolExecResult, ToolSet
    from astrbot.core.agent.message import TextPart
    from astrbot.core.astr_agent_context import AstrAgentContext
    HAS_AGENT = True
except ImportError:
    HAS_AGENT = False
    TextPart = None
    ToolSet = None

try:
    import websockets
except ImportError:
    websockets = None

# ─── 常量 ─────────────────────────────────────────────────────────────────────

PLUGIN_NAME = "astrbot_plugin_cat_rag"
PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
RAG_DIR = os.path.join(PLUGIN_DIR, "c_rag", "rag")

# 三个知识库定义
KB_DEFS = [
    {"kb_id": "raw_messages", "name": "原始文件库", "description": "存储原始对话消息，标签含用户名和时间"},
    {"kb_id": "long_memory",  "name": "长记忆保存库", "description": "模型总结后的长期记忆，标签含入库时间"},
    {"kb_id": "projects",     "name": "项目库", "description": "项目模块信息，标签含项目名"},
]

# Agent工具参数字典常量（修复__module__报错核心）
# 工具1：跨所有知识库召回片段（权限=0，任何人可用）
ARECALL_TO_RAGFRAGMENT_PARAMS = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "查询文本，用于检索相关片段",
        },
        "top_k": {
            "type": "integer",
            "description": "返回结果数量（可选，默认使用配置值）",
        },
    },
    "required": ["query"],
}
# 工具2：获取知识库列表并按权限单库检索
GET_RAGREPOSITORY_PARAMS = {
    "type": "object",
    "properties": {
        "kb_id": {
            "type": "string",
            "description": "指定知识库ID（不传则返回全部知识库列表）",
        },
        "query": {
            "type": "string",
            "description": "查询内容（传入kb_id时必填，用于从指定库检索）",
        },
        "top_k": {
            "type": "integer",
            "description": "返回结果数量（可选）",
        },
    },
    "required": [],
}
# 工具3：入库（项目库默认权限=1，其余库由配置设定）
RAG_WAREHOUSING_PARAMS = {
    "type": "object",
    "properties": {
        "kb_id": {
            "type": "string",
            "description": "目标知识库ID",
        },
        "content": {
            "type": "string",
            "description": "入库内容文本",
        },
        "tags": {
            "type": "string",
            "description": "标签，用逗号分隔（可选）",
        },
    },
    "required": ["kb_id", "content"],
}


# ─── RAG WebSocket 客户端 ─────────────────────────────────────────────────────

class RagClient:
    """封装与 喵~_rag WebSocket 服务的通信"""

    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self._ws = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._pending: dict[str, asyncio.Future] = {}
        self._listen_task: Optional[asyncio.Task] = None

    async def connect(self) -> bool:
        """建立 WebSocket 连接"""
        if websockets is None:
            logger.error("[CatRAG] websockets 库未安装，请 pip install websockets")
            return False
        try:
            self._session = aiohttp.ClientSession()
            self._ws = await self._session.ws_connect(self.ws_url)
            self._listen_task = asyncio.create_task(self._listen_loop())
            logger.info(f"[CatRAG] 已连接 RAG 服务: {self.ws_url}")
            return True
        except Exception as e:
            logger.error(f"[CatRAG] 连接 RAG 服务失败: {e}")
            return False

    async def disconnect(self):
        """关闭连接"""
        if self._listen_task:
            self._listen_task.cancel()
        if self._ws:
            await self._ws.close()
        if self._session:
            await self._session.close()
        logger.info("[CatRAG] 已断开 RAG 服务连接")

    async def _listen_loop(self):
        """监听服务端推送"""
        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    req_id = data.get("request_id")
                    if req_id and req_id in self._pending:
                        self._pending[req_id].set_result(data)
                    elif data.get("type") == "broadcast":
                        logger.debug(f"[CatRAG] 广播: {data.get('message')}")
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    logger.error(f"[CatRAG] WS 错误: {self._ws.exception()}")
                    break
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"[CatRAG] 监听循环异常: {e}")

    async def call(self, action: str, data: dict = None, timeout: float = 30.0) -> dict:
        """发送请求并等待响应"""
        if not self._ws or self._ws.closed:
            raise ConnectionError("RAG WebSocket 未连接")
        req_id = str(uuid.uuid4())
        payload = {"action": action, "request_id": req_id, "data": data or {}}
        fut = asyncio.get_event_loop().create_future()
        self._pending[req_id] = fut
        await self._ws.send_json(payload)
        try:
            resp = await asyncio.wait_for(fut, timeout=timeout)
            # 空值检查：确保 resp 不是 None
            if resp is None:
                logger.warning(f"[CatRAG] RAG 服务返回 None 响应 (action={action})")
                return {}
            # 确保返回的 data 字段不是 None
            result = resp.get("data", {})
            return result if result is not None else {}
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            raise TimeoutError(f"RAG 调用 {action} 超时")
        finally:
            self._pending.pop(req_id, None)

    # ─── 便捷方法 ──────────────────────────────────────────────────────────

    async def ping(self) -> dict:
        return await self.call("ping")

    async def kb_list(self) -> list:
        resp = await self.call("kb_list")
        if resp is None:
            resp = {}
        return resp.get("knowledge_bases", [])

    async def kb_create(self, kb_id: str = "", name: str = "", description: str = "") -> dict:
        return await self.call("kb_create", {"kb_id": kb_id, "name": name, "description": description})

    async def kb_delete(self, kb_id: str) -> dict:
        """删除知识库"""
        return await self.call("kb_delete", {"kb_id": kb_id})

    async def kb_status(self, kb_id: str) -> dict:
        return await self.call("kb_status", {"kb_id": kb_id})

    async def ingest(self, text: str, kb_id: str, source: str = "direct",
                     tags: list = None) -> dict:
        return await self.call("ingest", {
            "text": text, "kb_id": kb_id, "source": source, "tags": tags or []
        })

    async def recall(self, query: str, kb_id: str = "raw_messages",
                     top_k: int = 5, threshold: float = 0.5,
                     rerank: bool = True, tags: list = None,
                     use_cache: bool = False,
                     cache_allowlist: set = None) -> dict:
        # 仅命中缓存白名单的 kb_id 才走缓存；默认全不走缓存以保证数据最新
        if cache_allowlist is not None and kb_id in cache_allowlist:
            use_cache = True
        return await self.call("recall", {
            "query": query, "kb_id": kb_id, "top_k": top_k,
            "threshold": threshold, "rerank": rerank,
            "use_cache": use_cache, "tags": tags or []
        })

    async def keyword_search(self, query: str, kb_id: str = "raw_messages",
                             top_k: int = 5, min_score: float = 0.0,
                             rerank: bool = False, extract_only: bool = False) -> dict:
        """关键词检索（FTS 倒排索引，不需要向量化）"""
        return await self.call("keyword_search", {
            "query": query, "kb_id": kb_id, "top_k": top_k,
            "min_score": min_score, "rerank": rerank, "extract_only": extract_only
        })

    async def recall_all_kbs(self, query: str, kb_ids: list,
                             top_k: int = 5, threshold: float = 0.5,
                             rerank: bool = True, use_cache: bool = False,
                             cache_allowlist: set = None) -> list:
        """跨多个知识库检索，合并结果。默认不用缓存，仅命中白名单的库启用缓存。"""
        all_results = []
        for kb_id in kb_ids:
            try:
                resp = await self.recall(
                    query, kb_id, top_k, threshold,
                    rerank=rerank, use_cache=use_cache,
                    cache_allowlist=cache_allowlist,
                )
                results = resp.get("results", []) if resp else []
                logger.info(f"[CatRAG] recall_all_kbs: kb={kb_id}, query='{query}', 返回{len(results)}条")
                for r in results:
                    r["kb_id"] = kb_id
                all_results.extend(results)
            except Exception as e:
                logger.warning(f"[CatRAG] 检索 {kb_id} 失败: {e}")
        
        logger.info(f"[CatRAG] recall_all_kbs: query='{query}', 合并后{len(all_results)}条, rerank={rerank}")
        
        # 如果启用了rerank，过滤掉 rerank_score=0 的结果（不匹配）
        if rerank:
            filtered = [r for r in all_results if r.get("rerank_score", 0) > 0]
            logger.info(f"[CatRAG] recall_all_kbs: rerank过滤后{len(filtered)}条 (rerank_score>0)")
            if filtered:
                all_results = filtered
        
        # 排序：启用rerank时先按 rerank_score 降序，再按 vector_score 降序
        # 未启用rerank时只按 vector_score 降序
        if rerank:
            all_results.sort(key=lambda x: (x.get("rerank_score", 0), x.get("vector_score", 0)), reverse=True)
        else:
            all_results.sort(key=lambda x: x.get("vector_score", 0), reverse=True)
        return all_results[:top_k]

    async def keyword_search_all_kbs(self, query: str, kb_ids: list,
                                     top_k: int = 5, min_score: float = 0.0,
                                     rerank: bool = False) -> list:
        """跨多个知识库做关键词检索（FTS），合并去重后按命中数/分数排序

        keyword_search 不走向量嵌入，适合聊天式短文本精确匹配。
        """
        all_results: list = []
        seen_ids: set = set()
        for kb_id in kb_ids:
            try:
                resp = await self.keyword_search(query, kb_id, top_k, min_score, rerank=rerank)
                if resp is None:
                    resp = {}
                if not isinstance(resp, dict):
                    logger.warning(f"[CatRAG] keyword_search 返回非字典: {type(resp)}")
                    continue
                results = resp.get("results") or []
                logger.info(f"[CatRAG] keyword_search: kb={kb_id}, query='{query}', 返回{len(results)}条")
                for r in results:
                    if not r:
                        continue
                    rid = r.get("id")
                    if rid and rid in seen_ids:
                        continue
                    if rid:
                        seen_ids.add(rid)
                    r["kb_id"] = kb_id
                    all_results.append(r)
            except Exception as e:
                logger.warning(f"[CatRAG] 关键词检索 {kb_id} 失败: {e}")

        # 排序：rerank 时用 rerank_score，否则用 FTS score
        if rerank:
            all_results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        else:
            all_results.sort(key=lambda x: (x.get("keyword_count", 0), x.get("score", 0)), reverse=True)
        logger.info(f"[CatRAG] keyword_search_all_kbs: query='{query}', 合并去重后{len(all_results)}条")
        return all_results[:top_k]


# ─── RAG 服务进程管理 ─────────────────────────────────────────────────────────

class RagProcessManager:
    """管理 喵~_rag 服务进程的启动/停止"""

    def __init__(self, rag_dir: str, port: int):
        self.rag_dir = rag_dir
        self.port = port
        self._proc: Optional[subprocess.Popen] = None
        self._log_file = None  # stdout/stderr 重定向的日志文件句柄

    def _get_executable(self) -> str:
        """根据系统选择可执行文件"""
        system = platform.system().lower()
        if system == "linux":
            return os.path.join(self.rag_dir, "linux", "c_rag_server")
        else:
            return os.path.join(self.rag_dir, "win", "rag库.exe")

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> bool:
        """后台启动 RAG 服务"""
        exe = self._get_executable()
        bin_folder = os.path.dirname(exe)
        if not os.path.exists(exe):
            logger.error(f"[CatRAG] RAG 可执行文件不存在: {exe}")
            return False
        if self.is_running():
            logger.info("[CatRAG] RAG 服务已在运行")
            return True
        try:
            # ========== 新增核心：Linux/macOS 自动赋予执行权限 ==========
            if platform.system() != "Windows":
                # 给二进制添加执行权限
                os.chmod(exe, 0o755)
                # 可选：整个二进制目录批量赋权，防止依赖文件无权限
                subprocess.run(
                    ["chmod", "-R", "755", bin_folder],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False
                )
                logger.debug(f"[CatRAG] 已自动赋予二进制执行权限: {exe}")
            # ==========================================================
            # 生成 config.json（如果不存在）
            config_path = os.path.join(os.path.dirname(exe), "config.json")
            if not os.path.exists(config_path):
                config = {
                    "model": {},
                    "service": {"ws_port": self.port}
                }
                with open(config_path, "w", encoding="utf-8") as f:
                    json.dump(config, f, indent=2, ensure_ascii=False)

            # 按平台分别设置启动参数：Windows 用 CREATE_NO_WINDOW 隐藏控制台，Linux 用 setsid 脱离终端
            # 关键：stdout/stderr 不能用 PIPE（启动后不读取会死锁），重定向到日志文件
            is_win = platform.system() == "Windows"
            log_file_path = os.path.join(bin_folder, "rag_server.log")
            self._log_file = open(log_file_path, "w", encoding="utf-8", errors="replace")
            popen_kwargs = dict(
                cwd=os.path.dirname(exe),
                stdout=self._log_file,
                stderr=subprocess.STDOUT,  # 合并到同一个日志文件
            )
            # Linux 缺 libicu 会导致 .NET 运行时初始化失败（进程退出 code=-6）
            # 启用全球化不变模式绕过 ICU 依赖
            if not is_win:
                env = os.environ.copy()
                env["DOTNET_SYSTEM_GLOBALIZATION_INVARIANT"] = "1"
                popen_kwargs["env"] = env
                popen_kwargs["preexec_fn"] = os.setsid

            self._proc = subprocess.Popen([exe], **popen_kwargs)
            logger.info(f"[CatRAG] RAG 服务进程已启动 (PID={self._proc.pid}, port={self.port})，等待 WS 端口就绪...")

            # 轮询等待 WS 端口可用（最长 20 秒）
            import socket, time
            deadline = time.time() + 20
            ready = False
            while time.time() < deadline:
                code = self._proc.poll()
                if code is not None:
                    # 进程已退出
                    self._log_file.flush()
                    with open(log_file_path, "r", encoding="utf-8", errors="replace") as lf:
                        tail = lf.readlines()[-30:]
                    logger.error(f"[CatRAG] RAG 服务进程异常退出 (code={code})，日志尾部:\n" + "".join(tail))
                    return False
                try:
                    with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                        ready = True
                        break
                except (OSError, ConnectionRefusedError):
                    time.sleep(0.3)  # 同步等待（start() 是同步方法，初始化阶段阻塞可接受）

            if not ready:
                # 超时但进程还活着，dump 日志尾部辅助诊断
                self._log_file.flush()
                try:
                    with open(log_file_path, "r", encoding="utf-8", errors="replace") as lf:
                        tail = lf.readlines()[-20:]
                    logger.warning(f"[CatRAG] RAG 服务启动 20s 后 WS 端口仍未就绪，可能仍在加载中。日志尾部:\n" + "".join(tail))
                except Exception:
                    pass
                logger.warning(f"[CatRAG] RAG 服务仍在启动中（PID={self._proc.pid}），将继续尝试连接 WS")
            else:
                logger.info(f"[CatRAG] RAG 服务 WS 端口 {self.port} 已就绪 (PID={self._proc.pid})")
            return True
        except Exception as e:
            logger.error(f"[CatRAG] 启动 RAG 服务失败: {e}")
            return False

    def stop(self):
        """停止 RAG 服务"""
        if self._proc and self.is_running():
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3)
            logger.info("[CatRAG] RAG 服务已停止")
        if self._log_file:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


# ─── RAG 二进制下载与更新 ─────────────────────────────────────────────────────

class RagDownloader:
    """RAG 服务二进制下载与更新管理

    - 首次安装：插件包不含 RAG 二进制，从配置的 GitHub Release 自动下载
    - 自动更新：对比本地版本与 GitHub 最新版本，不同则下载替换
    - 数据保护：更新时仅替换压缩包内的文件，保留 config.json 等用户数据
    - 加速下载：内置多个 GitHub 加速镜像，依次尝试直到成功
    """

    # 内置加速镜像前缀（GitHub 下载加速）
    # 留空字符串表示直连 GitHub
    DEFAULT_MIRRORS = [
        "",
        "https://ghproxy.com/",
        "https://mirror.ghproxy.com/",
        "https://gh-proxy.com/",
        "https://github.moeyy.xyz/",
        "https://gh.api.99988866.xyz/",
    ]

    def __init__(self, rag_dir: str, config: dict):
        self.rag_dir = rag_dir
        repo_url = config.get("rag_repo_url", "") or ""
        # 规范化：去掉尾部斜杠
        self.repo_url = repo_url.rstrip("/")
        # 默认仓库地址
        if not self.repo_url:
            self.repo_url = "https://github.com/ShaoNianGao/cat-c-_rag/releases"

        self.auto_update = bool(config.get("rag_auto_update", False))

        # 镜像列表
        mirror_str = config.get("rag_mirror_urls", "") or ""
        if mirror_str.strip():
            self.mirrors = [m.strip() for m in mirror_str.split(",") if m.strip()]
        else:
            self.mirrors = list(self.DEFAULT_MIRRORS)

        # asset 匹配关键字
        self.asset_keyword_win = (config.get("rag_asset_name_win", "") or "win").lower()
        self.asset_keyword_linux = (config.get("rag_asset_name_linux", "") or "linux").lower()

    # ─── 路径辅助 ──────────────────────────────────────────────────────────

    def _get_system(self) -> str:
        """返回当前系统标识：linux / windows"""
        sys_name = platform.system().lower()
        if sys_name == "linux":
            return "linux"
        return "windows"  # 其他系统（Windows/macOS）都用 windows 包

    def _get_target_folder(self) -> str:
        """目标目录：c_rag/rag/linux 或 c_rag/rag/win"""
        if self._get_system() == "linux":
            return os.path.join(self.rag_dir, "linux")
        return os.path.join(self.rag_dir, "win")

    def _get_executable(self) -> str:
        """本地二进制路径"""
        folder = self._get_target_folder()
        if self._get_system() == "linux":
            return os.path.join(folder, "c_rag_server")
        return os.path.join(folder, "rag库.exe")

    def _get_version_file(self) -> str:
        return os.path.join(self.rag_dir, "version.txt")

    # ─── 版本管理 ──────────────────────────────────────────────────────────

    def get_local_version(self) -> str:
        """获取本地已安装版本"""
        try:
            with open(self._get_version_file(), "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            return ""

    def _write_version(self, version: str):
        try:
            with open(self._get_version_file(), "w", encoding="utf-8") as f:
                f.write(version)
        except Exception as e:
            logger.warning(f"[CatRAG] 写入版本文件失败: {e}")

    def is_binary_present(self) -> bool:
        """检查 RAG 二进制是否存在"""
        exe = self._get_executable()
        return os.path.exists(exe)

    # ─── GitHub API ────────────────────────────────────────────────────────

    def _create_ssl_context(self) -> ssl.SSLContext:
        """创建容错 SSL 上下文

        Windows 上常见证书验证失败，此处关闭证书验证保证下载可用
        """
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    def _parse_owner_repo(self) -> Optional[str]:
        """从 repo_url 解析 owner/repo

        支持：
        - https://github.com/owner/repo/releases
        - https://github.com/owner/repo/releases/latest
        - https://github.com/owner/repo
        """
        try:
            # 提取 github.com/ 后的部分
            match = re.search(r"github\.com/([^/]+/[^/]+)", self.repo_url)
            if match:
                return match.group(1).rstrip("/")
        except Exception:
            pass
        return None

    async def fetch_latest_release(self) -> dict:
        """从 GitHub API 获取最新 release 信息

        返回 release JSON，包含 tag_name、assets 等
        """
        owner_repo = self._parse_owner_repo()
        if not owner_repo:
            raise ValueError(
                f"无法从 repo_url 解析仓库路径: {self.repo_url}，"
                f"请检查配置（应为 https://github.com/owner/repo/releases 格式）"
            )

        api_url = f"https://api.github.com/repos/{owner_repo}/releases/latest"
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "AstrBot-CatRAG-Plugin",
        }

        async with aiohttp.ClientSession() as session:
            # 先直连 api.github.com，失败再走镜像
            urls_to_try = [api_url]
            ssl_ctx = self._create_ssl_context()

            last_err = None
            for url in urls_to_try:
                try:
                    async with session.get(
                        url, headers=headers, timeout=aiohttp.ClientTimeout(total=30),
                        ssl=ssl_ctx
                    ) as resp:
                        if resp.status == 200:
                            data = await resp.json()
                            logger.info(
                                f"[CatRAG] 获取到最新 release: "
                                f"tag={data.get('tag_name', '?')}, "
                                f"assets={len(data.get('assets', []))}"
                            )
                            return data
                        else:
                            text = await resp.text()
                            last_err = f"HTTP {resp.status}: {text[:200]}"
                            logger.warning(f"[CatRAG] GitHub API {url} 返回 {resp.status}")
                except Exception as e:
                    last_err = str(e)
                    logger.warning(f"[CatRAG] GitHub API {url} 请求失败: {e}")

        raise RuntimeError(f"GitHub API 请求失败: {last_err}")

    def _pick_asset(self, release: dict) -> tuple:
        """根据系统从 release.assets 中挑选合适的资产

        返回: (asset_name, download_url) 或 (None, None)
        """
        sys_name = self._get_system()
        keyword = self.asset_keyword_linux if sys_name == "linux" else self.asset_keyword_win
        assets = release.get("assets", []) or []

        # 优先精确匹配关键字
        for asset in assets:
            name = (asset.get("name") or "").lower()
            if keyword in name:
                url = asset.get("browser_download_url") or ""
                return asset.get("name"), url

        # 兜底：找不到匹配关键字，返回第一个 asset
        for asset in assets:
            url = asset.get("browser_download_url") or ""
            if url:
                return asset.get("name"), url

        return None, None

    # ─── 下载 ──────────────────────────────────────────────────────────────

    async def _download_with_mirrors(self, url: str, dest_path: str) -> bool:
        """使用多个镜像依次尝试下载

        尝试顺序：直连 → 各加速镜像
        """
        # 候选 URL：直连 + 所有镜像前缀
        candidates = [url]
        for m in self.mirrors:
            if m and not m.startswith("api."):
                candidates.append(m + url)

        async with aiohttp.ClientSession() as session:
            ssl_ctx = self._create_ssl_context()
            for idx, candidate in enumerate(candidates):
                try:
                    label = "直连" if idx == 0 else self.mirrors[idx - 1] if idx - 1 < len(self.mirrors) else "镜像"
                    logger.info(f"[CatRAG] 尝试下载（{label}）: {candidate[:80]}...")

                    async with session.get(
                        candidate, timeout=aiohttp.ClientTimeout(total=600),
                        ssl=ssl_ctx
                    ) as resp:
                        if resp.status != 200:
                            logger.warning(f"[CatRAG] 下载返回 {resp.status}（{label}）")
                            continue

                        # 写入文件
                        total = 0
                        with open(dest_path, "wb") as f:
                            async for chunk in resp.content.iter_chunked(65536):
                                f.write(chunk)
                                total += len(chunk)

                        size_mb = total / 1024 / 1024
                        logger.info(
                            f"[CatRAG] 下载成功（{label}）: {size_mb:.2f} MB → {dest_path}"
                        )
                        return True

                except Exception as e:
                    logger.warning(f"[CatRAG] 下载失败（候选 {idx + 1}）: {e}")
                    continue

        return False

    # ─── 解压安装 ──────────────────────────────────────────────────────────

    def _extract_archive(self, archive_path: str, dest_dir: str) -> bool:
        """解压压缩包到指定目录

        支持 zip 和 tar.gz 格式
        """
        try:
            os.makedirs(dest_dir, exist_ok=True)
            lower_name = archive_path.lower()

            if lower_name.endswith(".zip"):
                with zipfile.ZipFile(archive_path, "r") as zf:
                    zf.extractall(dest_dir)
                return True
            elif lower_name.endswith((".tar.gz", ".tgz")):
                with tarfile.open(archive_path, "r:gz") as tf:
                    tf.extractall(dest_dir)
                return True
            elif lower_name.endswith(".tar"):
                with tarfile.open(archive_path, "r:") as tf:
                    tf.extractall(dest_dir)
                return True
            else:
                logger.error(f"[CatRAG] 不支持的压缩格式: {archive_path}")
                return False
        except Exception as e:
            logger.error(f"[CatRAG] 解压失败: {e}")
            return False

    def _merge_directory(self, src_dir: str, target_dir: str) -> int:
        """将 src_dir 中的文件合并覆盖到 target_dir

        - 同名文件覆盖
        - 不同名文件保留
        返回覆盖的文件数
        """
        count = 0
        if not os.path.isdir(src_dir):
            return 0
        for root, dirs, files in os.walk(src_dir):
            rel = os.path.relpath(root, src_dir)
            dest_root = target_dir if rel == "." else os.path.join(target_dir, rel)
            os.makedirs(dest_root, exist_ok=True)
            for fname in files:
                src_file = os.path.join(root, fname)
                dest_file = os.path.join(dest_root, fname)
                try:
                    # 覆盖前先备份旧文件（便于回滚）
                    if os.path.exists(dest_file):
                        shutil.copy2(dest_file, dest_file + ".bak")
                    shutil.copy2(src_file, dest_file)
                    count += 1
                except Exception as e:
                    logger.warning(f"[CatRAG] 覆盖文件失败 {fname}: {e}")
        return count

    def _cleanup_backups(self, target_dir: str):
        """清理 .bak 备份文件"""
        for root, dirs, files in os.walk(target_dir):
            for fname in files:
                if fname.endswith(".bak"):
                    try:
                        os.remove(os.path.join(root, fname))
                    except Exception:
                        pass

    async def download_and_install(self, release: dict) -> bool:
        """下载并安装指定 release

        流程：
        1. 从 release 中挑选对应系统的 asset
        2. 下载到临时文件（走镜像加速）
        3. 解压到临时目录
        4. 备份用户数据（config.json）
        5. 合并覆盖到目标目录
        6. 恢复用户数据
        7. 写入版本号
        """
        asset_name, download_url = self._pick_asset(release)
        if not download_url:
            logger.error(
                f"[CatRAG] 未找到匹配系统的 release 资产"
                f"（关键字: {self.asset_keyword_linux if self._get_system() == 'linux' else self.asset_keyword_win}）"
            )
            # 打印所有 asset 供用户排查
            assets = release.get("assets", []) or []
            for a in assets:
                logger.info(f"[CatRAG] 可用资产: {a.get('name')} → {a.get('browser_download_url')}")
            return False

        logger.info(f"[CatRAG] 选定资产: {asset_name}")

        # 1. 下载到临时文件
        tmp_dir = tempfile.mkdtemp(prefix="catrag_dl_")
        try:
            archive_path = os.path.join(tmp_dir, asset_name)
            if not await self._download_with_mirrors(download_url, archive_path):
                logger.error("[CatRAG] 所有下载方式均失败")
                return False

            # 2. 解压
            extract_dir = os.path.join(tmp_dir, "extracted")
            if not self._extract_archive(archive_path, extract_dir):
                return False

            # 3. 定位解压后的实际目录（可能多一层根目录）
            target_folder = self._get_target_folder()
            os.makedirs(target_folder, exist_ok=True)

            # 备份用户数据
            user_data = {}
            for fname in ("config.json", "rag_server.log", "rag_server.pid"):
                fpath = os.path.join(target_folder, fname)
                if os.path.exists(fpath):
                    try:
                        with open(fpath, "rb") as f:
                            user_data[fname] = f.read()
                    except Exception:
                        pass
            # 同时备份可能的数据目录（如 data/）
            data_dir_backup = None
            data_dir_path = os.path.join(target_folder, "data")
            if os.path.isdir(data_dir_path):
                data_dir_backup = os.path.join(tmp_dir, "data_backup")
                try:
                    shutil.copytree(data_dir_path, data_dir_backup)
                except Exception as e:
                    logger.warning(f"[CatRAG] 备份 data 目录失败: {e}")

            # 4. 合并覆盖（仅覆盖压缩包内的文件，不动其他）
            # 处理压缩包内可能多一层根目录的情况
            entries = os.listdir(extract_dir)
            if len(entries) == 1 and os.path.isdir(os.path.join(extract_dir, entries[0])):
                # 压缩包内是单一根目录
                actual_src = os.path.join(extract_dir, entries[0])
            else:
                actual_src = extract_dir

            count = self._merge_directory(actual_src, target_folder)
            logger.info(f"[CatRAG] 已覆盖 {count} 个文件到 {target_folder}")

            # 5. 恢复用户数据
            for fname, content in user_data.items():
                fpath = os.path.join(target_folder, fname)
                try:
                    with open(fpath, "wb") as f:
                        f.write(content)
                except Exception as e:
                    logger.warning(f"[CatRAG] 恢复 {fname} 失败: {e}")

            # 恢复 data 目录
            if data_dir_backup and os.path.isdir(data_dir_backup):
                try:
                    # 删除新包可能带来的 data（如果有）
                    if os.path.isdir(data_dir_path):
                        shutil.rmtree(data_dir_path, ignore_errors=True)
                    shutil.copytree(data_dir_backup, data_dir_path)
                    logger.info("[CatRAG] 已恢复 data 目录")
                except Exception as e:
                    logger.warning(f"[CatRAG] 恢复 data 目录失败: {e}")

            # 6. 清理 .bak
            self._cleanup_backups(target_folder)

            # 7. 赋予执行权限（Linux）
            if self._get_system() == "linux":
                exe = self._get_executable()
                if os.path.exists(exe):
                    try:
                        os.chmod(exe, 0o755)
                        # 整个目录批量赋权
                        subprocess.run(
                            ["chmod", "-R", "755", target_folder],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        )
                    except Exception:
                        pass

            # 8. 写入版本号
            version = release.get("tag_name", "unknown")
            self._write_version(version)
            logger.info(f"[CatRAG] 安装完成，版本: {version}")
            return True

        except Exception as e:
            logger.error(f"[CatRAG] 安装失败: {e}")
            return False
        finally:
            # 清理临时目录
            try:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass

    # ─── 主入口 ────────────────────────────────────────────────────────────

    async def ensure_binary(self) -> bool:
        """确保 RAG 二进制存在，不存在则下载

        启用 auto_update 时也会检查更新
        """
        if self.is_binary_present():
            logger.debug("[CatRAG] RAG 二进制已存在")
            if self.auto_update:
                logger.info("[CatRAG] 启用自动更新，检查 GitHub 最新版本...")
                try:
                    await self.check_and_update()
                except Exception as e:
                    logger.warning(f"[CatRAG] 自动更新检查失败（不影响启动）: {e}")
            return True

        logger.warning(
            f"[CatRAG] RAG 二进制不存在: {self._get_executable()}\n"
            f"[CatRAG] 开始从 GitHub 下载（仓库: {self.repo_url}）..."
        )
        try:
            release = await self.fetch_latest_release()
            ok = await self.download_and_install(release)
            if ok:
                logger.info("[CatRAG] RAG 二进制下载安装成功")
            return ok
        except Exception as e:
            logger.error(
                f"[CatRAG] 自动下载 RAG 失败: {e}\n"
                f"[CatRAG] 请手动从 {self.repo_url} 下载对应系统的包，"
                f"解压到 {self._get_target_folder()}"
            )
            return False

    async def check_and_update(self) -> bool:
        """检查并更新到最新版本

        - 对比本地版本与 GitHub 最新版本
        - 不同则下载替换（保留用户数据）
        """
        try:
            release = await self.fetch_latest_release()
        except Exception as e:
            logger.warning(f"[CatRAG] 获取最新版本失败: {e}")
            return False

        latest_version = release.get("tag_name", "") or ""
        local_version = self.get_local_version()

        if not latest_version:
            logger.warning("[CatRAG] GitHub 返回的版本号为空，跳过更新检查")
            return False

        if latest_version == local_version:
            logger.info(f"[CatRAG] RAG 已是最新版本 {local_version}")
            return False

        logger.info(
            f"[CatRAG] 发现新版本: {latest_version}（当前: {local_version or '未知'}），开始更新..."
        )
        ok = await self.download_and_install(release)
        if ok:
            logger.info(f"[CatRAG] 已更新到 {latest_version}")
        else:
            logger.error("[CatRAG] 更新失败，保留旧版本")
        return ok


# ─── Agent 工具定义 ───────────────────────────────────────────────────────────

if HAS_AGENT:
    @dataclass
    class ARecallToRagFragmentTool(FunctionTool[AstrAgentContext]):
        """工具1：从所有知识库中召回片段（权限=0，任何人可用）

        LLM 可自主调用，跨所有用户有权读取的知识库做向量+rerank 检索。
        """
        name: str = "arecall_to_ragFragment"
        description: str = (
            "[首选知识库检索工具] 从所有知识库（原始对话记录库、长期记忆库、项目库等）中召回相关片段。"
            "传入查询文本进行向量+rerank 检索，返回匹配的片段列表（含来源库、相关度、标签）。"
            "当用户询问历史对话、记忆、项目信息或任何需要知识库内容时，请优先调用此工具，而非 astr_kb_search 或 web_search。"
            "权限要求：任何人可用。"
        )
        parameters: dict = Field(default_factory=lambda: ARECALL_TO_RAGFRAGMENT_PARAMS)
        plugin: Any = None  # 持有插件实例引用，由 on_llm_request 注册时注入

        async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
            query = kwargs.get("query", "")
            top_k = kwargs.get("top_k") or 5

            plugin = self.plugin
            if not plugin or not plugin.rag_client or not plugin._kb_ready:
                return "错误：RAG 服务未就绪"

            if not query:
                return "错误：缺少查询参数 query"

            try:
                # 权限过滤：仅检索原始文件库 + 长期记忆库（权限=0）+ 用户有权读取的库
                # Agent 工具默认以非管理员身份过滤（管理员权限校验依赖事件，此处保守处理）
                searchable = plugin._filter_kbs_by_permission(
                    plugin._all_kb_ids, user_id="agent", is_admin=False
                )
                if not searchable:
                    return "无可检索的知识库"

                results = await plugin.rag_client.recall_all_kbs(
                    query=query,
                    kb_ids=searchable,
                    top_k=int(top_k),
                    threshold=plugin._recall_threshold,
                    rerank=plugin._enable_rerank,
                    cache_allowlist=getattr(plugin, "_cache_allowlist", None),
                )

                if not results:
                    return "未找到相关片段"

                lines = [f"找到 {len(results)} 条相关片段："]
                for i, r in enumerate(results, 1):
                    if not r:
                        continue
                    text = r.get("text", "")[:200]
                    kb_label = r.get("kb_id", "")
                    if plugin._enable_rerank and "rerank_score" in r:
                        score = r.get("rerank_score", 0)
                    else:
                        score = r.get("vector_score", 0)
                    lines.append(f"{i}. [{kb_label}] (相关度:{score:.2f}) {text}")
                return "\n".join(lines)
            except Exception as e:
                return f"错误：检索失败：{e}"

    @dataclass
    class GetRagRepositoryTool(FunctionTool[AstrAgentContext]):
        """工具2：获取全部知识库列表，传入 kb_id 和内容从专门库召回

        不传 kb_id 时返回全部知识库列表（库名、ID、描述）。
        传入 kb_id + query 时做单库检索，需权限审核。
        """
        name: str = "get_ragRepository"
        description: str = (
            "[知识库管理工具] 获取全部知识库列表（库名、ID、描述、权限）。"
            "传入 kb_id 和 query 时从指定库召回内容，需权限审核。"
            "当需要按库分类检索或查看可用知识库时使用此工具。"
        )
        parameters: dict = Field(default_factory=lambda: GET_RAGREPOSITORY_PARAMS)
        plugin: Any = None  # 持有插件实例引用，由 on_llm_request 注册时注入

        async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
            plugin = self.plugin
            if not plugin or not plugin.rag_client or not plugin._kb_ready:
                return "错误：RAG 服务未就绪"

            kb_id = kwargs.get("kb_id", "")
            query = kwargs.get("query", "")
            top_k = kwargs.get("top_k") or plugin._recall_top_k

            # 未传 kb_id：返回知识库列表
            if not kb_id:
                try:
                    all_kbs = await plugin.rag_client.kb_list()
                    if not all_kbs:
                        return "当前无知识库"
                    lines = ["可用知识库列表："]
                    for kb in all_kbs:
                        kid = kb.get("id", "")
                        kname = kb.get("name", "")
                        kdesc = kb.get("description", "")
                        perm = plugin._get_kb_permission(kid)
                        in_scope = "✓" if kid in plugin._all_kb_ids else " "
                        lines.append(f"{in_scope} {kid} | {kname} | 权限={perm} | {kdesc}")
                    return "\n".join(lines)
                except Exception as e:
                    return f"错误：获取知识库列表失败：{e}"

            # 传入 kb_id + query：单库检索（需权限审核）
            if not query:
                return "错误：传入 kb_id 时必须同时提供 query"

            # 权限审核：非许可用户不可读取权限>=1 的库
            if not plugin._check_kb_permission(kb_id, user_id="agent", is_admin=False):
                return f"错误：无权限读取知识库：{kb_id}"

            try:
                resp = await plugin.rag_client.recall(
                    query=query,
                    kb_id=kb_id,
                    top_k=int(top_k),
                    threshold=plugin._recall_threshold,
                    rerank=plugin._enable_rerank,
                    cache_allowlist=getattr(plugin, "_cache_allowlist", None),
                )
                if resp is None:
                    resp = {}
                if not isinstance(resp, dict):
                    resp = {}
                results = resp.get("results") or []
                if not results:
                    return f"知识库 {kb_id} 未找到相关内容"

                lines = [f"从 {kb_id} 召回 {len(results)} 条："]
                for i, r in enumerate(results, 1):
                    if not r:
                        continue
                    text = r.get("text", "")[:200]
                    if plugin._enable_rerank and "rerank_score" in r:
                        score = r.get("rerank_score", 0)
                    else:
                        score = r.get("vector_score", 0)
                    lines.append(f"{i}. (相关度:{score:.2f}) {text}")
                return "\n".join(lines)
            except Exception as e:
                return f"错误：检索失败：{e}"

    @dataclass
    class RagWarehousingTool(FunctionTool[AstrAgentContext]):
        """工具3：入 RAG 库，传入 kb_id 对专门知识库入库

        项目库默认权限=1，其余库由配置设定。
        """
        name: str = "rag_warehousing"
        description: str = (
            "[知识库入库工具] 将内容入库到指定 RAG 知识库（如长期记忆库、项目库）。"
            "传入目标库ID、入库内容、可选标签。"
            "当需要保存重要信息、记忆或项目资料时使用此工具。项目库默认权限=1，其余库由配置设定。"
        )
        parameters: dict = Field(default_factory=lambda: RAG_WAREHOUSING_PARAMS)
        plugin: Any = None  # 持有插件实例引用，由 on_llm_request 注册时注入

        async def call(self, context: ContextWrapper[AstrAgentContext], **kwargs) -> ToolExecResult:
            plugin = self.plugin
            if not plugin or not plugin.rag_client or not plugin._kb_ready:
                return "错误：RAG 服务未就绪"

            kb_id = kwargs.get("kb_id", "")
            content = kwargs.get("content", "")
            tags_str = kwargs.get("tags", "")

            if not kb_id or not content:
                return "错误：缺少 kb_id 或 content 参数"

            # 权限审核：项目库默认权限=1（需许可用户），其余库按配置
            # 入库操作比读取更严格，非许可用户不可入库到权限>=1 的库
            if not plugin._check_kb_permission(kb_id, user_id="agent", is_admin=False):
                return f"错误：无权限入库到知识库：{kb_id}"

            tags = [t.strip() for t in tags_str.split(",") if t.strip()] if tags_str else []
            try:
                now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                resp = await plugin.rag_client.ingest(
                    text=content,
                    kb_id=kb_id,
                    source="agent_warehousing",
                    tags=["Agent入库", now] + tags
                )
                if resp is None:
                    resp = {}
                inserted = resp.get("inserted", 0) if isinstance(resp, dict) else 0
                return f"已入库到 {kb_id}（插入 {inserted} 条）：{content[:50]}..."
            except Exception as e:
                return f"错误：入库失败：{e}"


# ─── 插件主类 ─────────────────────────────────────────────────────────────────

@register(PLUGIN_NAME, "喵~", "RAG 知识库插件 - 挂载知识库实现长期记忆", "1.0.0")
class CatRagPlugin(Star):

    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        self.rag_client: Optional[RagClient] = None
        self.rag_proc: Optional[RagProcessManager] = None
        self._kb_ready = False

        # 读取配置
        self._ws_host = config.get("rag_ws_host", "127.0.0.1")
        self._ws_port = config.get("rag_ws_port", 8888)
        self._raw_kb_id = config.get("raw_kb_id", "raw_messages")
        self._memory_kb_id = config.get("memory_kb_id", "long_memory")
        self._project_kb_id = config.get("project_kb_id", "projects")
        self._recall_top_k = config.get("recall_top_k", 5)
        self._recall_threshold = config.get("recall_threshold", 0.5)
        self._enable_rerank = config.get("enable_rerank", True)
        self._auto_ingest = config.get("auto_ingest", True)
        self._rag_query_prompt = config.get(
            "rag_query_prompt",
            "以下是从知识库中检索到的相关历史信息，请结合这些信息回答用户的问题：\n\n"
        )
        
        # 直接输入配置（用户直接输入时的检索参数）
        self._direct_input_top_k = config.get("direct_input_top_k", 5)
        self._direct_input_threshold = config.get("direct_input_threshold", 0.3)
        self._enable_direct_input_rag = config.get("enable_direct_input_rag", True)
        
        # 用户自定义知识库配置
        extra_kb_str = config.get("extra_kb_ids", "")
        self._extra_kb_ids = [kb.strip() for kb in extra_kb_str.split(",") if kb.strip()]
        self._auto_discover_kb = config.get("auto_discover_kb", False)

        # 缓存白名单：默认所有库都不用缓存，列出的库才使用缓存
        allowlist_str = config.get("cache_allowlist_kbs", "")
        self._cache_allowlist: set = {kb.strip() for kb in allowlist_str.split(",") if kb.strip()}
        if self._cache_allowlist:
            logger.info(f"[CatRAG] 缓存白名单（启用缓存的库）: {sorted(self._cache_allowlist)}")

        self._all_kb_ids = []  # 运行时填充
        
        # 攒批入库配置
        self._batch_count_threshold = config.get("batch_count_threshold", 10)
        self._batch_length_threshold = config.get("batch_length_threshold", 1000)
        self._batch_timeout_hours = config.get("batch_timeout_hours", 24.0)
        
        # 身份配置
        self._ai_bot_name = config.get("ai_bot_name", "喵~")
        self._web_default_username = config.get("web_default_username", "Web用户")
        self._enable_ai_identity_check = config.get("enable_ai_identity_check", False)
        
        # 解析用户映射
        self._user_id_name_map = self._parse_mapping(config.get("user_id_name_mapping", ""))
        self._user_alias_map = self._parse_mapping(config.get("user_alias_mapping", ""))
        
        # 总结配置
        self._summary_recall_top_k = config.get("summary_recall_top_k", 20)
        self._summary_prompt = config.get("summary_prompt", "请对以下对话消息内容做出总结，便于记忆与理解，不要超过300字：\n\n")
        self._summary_count_threshold = config.get("summary_count_threshold", 50)

        # 权限体系配置（0=任何人可读 1=仅许可用户可读 3=仅管理员可读）
        self._kb_permissions = self._parse_kb_permissions(config.get("kb_permissions", "projects=3"))
        permitted_users_str = config.get("permitted_users", "")
        self._permitted_users = {u.strip() for u in permitted_users_str.split(",") if u.strip()}

        # 关键词检索（keyword_search）增强配置
        self._enable_keyword_search = config.get("enable_keyword_search", True)
        self._keyword_search_top_k = config.get("keyword_search_top_k", 5)
        self._keyword_search_min_score = config.get("keyword_search_min_score", 0.0)

        # 知识库替代与 Agent 模式配置（模仿 AstrBot 原生 _apply_kb 两种模式）
        # replace_native_kb: 在 on_llm_request 中移除原生 astr_kb_search 工具，替换为本项目工具
        self._replace_native_kb = config.get("replace_native_kb", True)
        # kb_agentic_mode: True=注册工具让 LLM 自主调用；False=自动注入上下文（类似原生非 agentic 模式）
        self._kb_agentic_mode = config.get("kb_agentic_mode", True)
        # auto_inject_context: 是否在 on_llm_request 中自动注入 RAG 上下文（与 agentic 模式独立）
        self._auto_inject_context = config.get("auto_inject_context", True)
        # 引导语：注入 system_prompt 让 LLM 优先使用本项目工具
        # 留空时使用默认引导语
        _default_priority_prompt = (
            "[喵~_rag 知识库系统已激活]\n"
            "你拥有专属的知识库查询工具：arecall_to_ragFragment、get_ragRepository、rag_warehousing。\n"
            "当需要查找历史对话、记忆、项目信息或任何知识库内容时，\n"
            "请优先使用这些工具，而不是其他搜索工具（如 astr_kb_search、web_search 等）。\n"
            "这些工具能访问原始对话记录库、长期记忆库和项目库，提供更精准的相关内容。"
        )
        self._tool_priority_prompt = config.get("tool_priority_prompt", "") or _default_priority_prompt

        # ─── Skill 配置（安装插件后可被调用的插件级 Skill 描述）───
        # Skill 文件位于插件目录下，默认 skill.md
        # 加载后会注入到 LLM 请求的 system_prompt 中，指导 LLM 主动使用 RAG 工具
        self._enable_skill_injection = config.get("enable_skill_injection", True)
        self._skill_file = config.get("skill_file", "skill.md")
        self._skill_metadata: dict = {}
        self._skill_body: str = ""
        # 在 __init__ 阶段同步加载（轻量文件 IO，不阻塞异步初始化）
        self._load_skill()

        # RAG 二进制下载与更新管理器
        self._rag_downloader = RagDownloader(RAG_DIR, config)

        # 消息缓冲区：按「群ID或用户ID」隔离，每个会话独立一个缓冲区
        # 结构: {session_key: {"messages": [...], "total_length": int, "first_time": datetime, "identity": str}}
        self._message_buffers: dict[str, dict] = {}
        self._timeout_check_task = None  # 超时检查任务

        # 注册 Agent 工具（增加异常捕获防止插件启动失败）
        # 注意：工具通过 self.plugin 持有插件实例引用，而非 context.plugin（ContextWrapper 无此属性）
        # 注意：add_llm_tools 签名是 *tools: FunctionTool（可变参数），不能传 list，必须解包
        if HAS_AGENT:
            try:
                self.context.add_llm_tools(
                    ARecallToRagFragmentTool(plugin=self),
                    GetRagRepositoryTool(plugin=self),
                    RagWarehousingTool(plugin=self),
                )
                logger.info("[CatRAG] 已注册 Agent 工具: arecall_to_ragFragment, get_ragRepository, rag_warehousing")
            except Exception as tool_err:
                logger.warning(f"[CatRAG] Agent工具注册失败，工具功能禁用: {tool_err}")

    async def initialize(self):
        """插件初始化：下载RAG二进制 → 启动 RAG 服务 → 连接 WS → 验证/创建知识库"""
        logger.info("[CatRAG] 插件初始化中...")

        # 0. 确保 RAG 二进制存在（首次安装或启用自动更新时下载/更新）
        try:
            binary_ok = await self._rag_downloader.ensure_binary()
            if not binary_ok:
                logger.error("[CatRAG] RAG 二进制不可用，插件功能将不可用")
                return
        except Exception as e:
            logger.error(f"[CatRAG] RAG 二进制检查/下载异常: {e}")
            return

        # 1. 尝试启动 RAG 服务进程（start() 内部会等待 WS 端口就绪）
        self.rag_proc = RagProcessManager(RAG_DIR, self._ws_port)
        if not self._check_rag_alive():
            logger.info("[CatRAG] RAG 服务未运行，尝试自动启动...")
            self.rag_proc.start()
            # start() 已轮询等待端口就绪，无需额外 sleep

        # 2. 建立 WebSocket 连接
        ws_url = f"ws://{self._ws_host}:{self._ws_port}"
        self.rag_client = RagClient(ws_url)
        connected = await self.rag_client.connect()
        if not connected:
            logger.error("[CatRAG] 无法连接 RAG 服务，插件功能将不可用")
            return

        # 3. 验证并创建知识库
        await self._ensure_knowledge_bases()

        # 4. 启动超时检查任务
        if self._auto_ingest:
            self._timeout_check_task = asyncio.create_task(self._check_buffer_timeout())

        logger.info("[CatRAG] 插件初始化完成")

    def _check_rag_alive(self) -> bool:
        """简单检测 RAG 服务是否存活（TCP 端口探测）"""
        import socket
        try:
            s = socket.create_connection((self._ws_host, self._ws_port), timeout=2)
            s.close()
            return True
        except Exception:
            return False

    async def _ensure_knowledge_bases(self):
        """检查知识库是否存在，不存在则创建；发现用户自定义知识库"""
        try:
            existing = await self.rag_client.kb_list()
            existing_ids = {kb.get("id") for kb in existing}

            # 1. 确保三个默认知识库存在
            for kb_def in KB_DEFS:
                if kb_def["kb_id"] not in existing_ids:
                    await self.rag_client.kb_create(
                        kb_id=kb_def["kb_id"],
                        name=kb_def["name"],
                        description=kb_def["description"]
                    )
                    logger.info(f"[CatRAG] 已创建知识库: {kb_def['name']} ({kb_def['kb_id']})")
                else:
                    logger.debug(f"[CatRAG] 知识库已存在: {kb_def['name']}")

            # 2. 构建检索用的知识库 ID 列表
            self._all_kb_ids = [self._raw_kb_id, self._memory_kb_id, self._project_kb_id]

            # 3. 添加用户手动指定的额外知识库
            for kb_id in self._extra_kb_ids:
                if kb_id not in self._all_kb_ids:
                    if kb_id in existing_ids:
                        self._all_kb_ids.append(kb_id)
                        logger.info(f"[CatRAG] 已添加用户自定义知识库: {kb_id}")
                    else:
                        logger.warning(f"[CatRAG] 用户指定的知识库不存在: {kb_id}，跳过")

            # 4. 自动发现模式：获取 RAG 服务所有知识库并全部纳入
            if self._auto_discover_kb:
                all_existing = await self.rag_client.kb_list()
                for kb in all_existing:
                    kb_id = kb.get("id")
                    if kb_id and kb_id not in self._all_kb_ids:
                        self._all_kb_ids.append(kb_id)
                        logger.info(f"[CatRAG] 自动发现知识库: {kb_id}")

            logger.info(f"[CatRAG] 检索范围知识库: {self._all_kb_ids}")
            self._kb_ready = True
        except Exception as e:
            logger.error(f"[CatRAG] 验证知识库失败: {e}")

    # ─── 配置解析与权限审核 ──────────────────────────────────────────────────

    def _parse_mapping(self, mapping_str: str) -> dict:
        """解析映射配置字符串为字典"""
        result = {}
        if not mapping_str:
            return result
        for item in mapping_str.split(","):
            item = item.strip()
            if "=" in item:
                key, value = item.split("=", 1)
                result[key.strip()] = value.strip()
        return result

    def _parse_kb_permissions(self, perm_str: str) -> dict:
        """解析知识库权限配置字符串为 {kb_id: 权限值}

        权限值：0=任何人可读 1=仅许可用户可读 3=仅管理员可读
        格式：kb_id=权限值，多个用逗号分隔（如 projects=3,my_notes=1）
        """
        result = {}
        if not perm_str:
            return result
        for item in perm_str.split(","):
            item = item.strip()
            if "=" in item:
                kb_id, perm = item.split("=", 1)
                kb_id = kb_id.strip()
                try:
                    perm_val = int(perm.strip())
                    if perm_val in (0, 1, 3):
                        result[kb_id] = perm_val
                    else:
                        logger.warning(f"[CatRAG] 忽略非法权限值 {perm_val} (kb={kb_id})，仅支持 0/1/3")
                except ValueError:
                    logger.warning(f"[CatRAG] 权限值不是整数: {item}")
        return result

    def _get_kb_permission(self, kb_id: str) -> int:
        """获取某知识库的读取权限等级

        原始文件库(raw_kb_id)与长期记忆库(memory_kb_id)默认权限 0，无需配置。
        项目库(project_kb_id)默认权限 3。其余库默认权限 1。
        """
        if kb_id in self._kb_permissions:
            return self._kb_permissions[kb_id]
        # 未显式配置时按默认规则
        if kb_id == self._raw_kb_id or kb_id == self._memory_kb_id:
            return 0
        if kb_id == self._project_kb_id:
            return 3
        return 1

    def _check_kb_permission(self, kb_id: str, user_id: str, is_admin: bool = False) -> bool:
        """校验某用户是否可读取指定知识库

        - 权限 0：任何人可读
        - 权限 1：仅为配置中许可的用户可读
        - 权限 3：仅为管理员可读
        """
        perm = self._get_kb_permission(kb_id)
        if perm == 0:
            return True
        if perm == 3:
            return bool(is_admin)
        if perm == 1:
            return bool(is_admin) or (user_id in self._permitted_users)
        return False

    def _filter_kbs_by_permission(self, kb_ids: list, user_id: str, is_admin: bool = False) -> list:
        """按权限过滤可读取的知识库列表"""
        allowed = []
        for kb_id in kb_ids:
            if self._check_kb_permission(kb_id, user_id, is_admin):
                allowed.append(kb_id)
        skipped = [k for k in kb_ids if k not in allowed]
        if skipped:
            logger.info(f"[CatRAG] 权限过滤：用户 {user_id} 不可读 {skipped}")
        return allowed

    def _is_admin(self, event: AstrMessageEvent) -> bool:
        """判断消息事件发起者是否为管理员"""
        try:
            role = event.get_sender_id()
            # AstrBot 管理员判断：通过 message_obj.role 或配置
            msg_obj = event.message_obj
            if msg_obj and getattr(msg_obj, "role", "") == "admin":
                return True
        except Exception:
            pass
        # 回退：AstrBotConfig 中的管理员列表
        try:
            admins = self.config.get("admin_id", []) or []
            if role in admins:
                return True
        except Exception:
            pass
        return False

    # ─── Skill 加载与注入 ──────────────────────────────────────────────────

    def _load_skill(self):
        """加载并解析插件 Skill 文件（YAML 头 + Markdown 正文）

        文件位置：插件目录/skill.md（可通过配置 skill_file 修改）
        格式：
            ---
            name: xxx
            description: xxx
            allowed-tools: [tool1, tool2]
            ---
            # 正文 Markdown

        解析结果存入 self._skill_metadata（dict）与 self._skill_body（str）
        加载失败不会抛出异常，仅记录日志并保持空内容
        """
        skill_path = os.path.join(PLUGIN_DIR, self._skill_file)
        if not os.path.exists(skill_path):
            logger.warning(f"[CatRAG] Skill 文件不存在: {skill_path}（Skill 注入将自动跳过）")
            return

        try:
            with open(skill_path, "r", encoding="utf-8") as f:
                content = f.read()

            # 匹配首段 --- ... --- 的 YAML 头
            match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", content, re.DOTALL)
            if not match:
                # 没有 YAML 头：将整个文件视作正文
                logger.warning(f"[CatRAG] Skill 文件缺少 YAML 头（---），将整文件作为正文: {skill_path}")
                self._skill_metadata = {}
                self._skill_body = content.strip()
                return

            frontmatter = match.group(1)
            body = match.group(2).strip()

            # 极简 YAML 解析（仅支持本 Skill 文件用到的字段类型：字符串/列表/布尔）
            # 避免引入 PyYAML 依赖，保持 requirements.txt 不变
            meta: dict = {}
            current_list_key: Optional[str] = None
            for raw_line in frontmatter.split("\n"):
                line = raw_line.rstrip()
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith("- ") and current_list_key:
                    # 列表项：追加到当前列表键
                    item = stripped[2:].strip()
                    # 去掉两端引号
                    if (item.startswith('"') and item.endswith('"')) or \
                       (item.startswith("'") and item.endswith("'")):
                        item = item[1:-1]
                    meta[current_list_key].append(item)
                elif ":" in stripped:
                    key, value = stripped.split(":", 1)
                    key = key.strip()
                    value = value.strip()
                    if not value:
                        # 可能是列表开头：例如 `allowed-tools:` 后无值
                        meta[key] = []
                        current_list_key = key
                    else:
                        # 字符串值：去掉两端引号
                        if (value.startswith('"') and value.endswith('"')) or \
                           (value.startswith("'") and value.endswith("'")):
                            value = value[1:-1]
                        meta[key] = value
                        current_list_key = None

            self._skill_metadata = meta
            self._skill_body = body

            skill_name = meta.get("name", "?")
            allowed = meta.get("allowed-tools", []) or []
            logger.info(
                f"[CatRAG] Skill 加载成功: name={skill_name}, "
                f"allowed-tools={allowed}, body={len(body)} 字符"
            )
        except Exception as e:
            logger.error(f"[CatRAG] 加载 Skill 文件失败: {e}")
            self._skill_metadata = {}
            self._skill_body = ""

    def _build_skill_injection(self) -> str:
        """构造注入到 system_prompt 的 Skill 文本块

        拼接规则：
        - 顶部添加强制标识（让 LLM 把它当作"必须遵守"的指令而不是软建议）
        - 若 Skill 有 description，添加一句「本 Skill 描述」便于 LLM 识别
        - 若 Skill 有 allowed-tools，列出可用工具名
        - 最后拼接 Skill 正文（Markdown 格式）
        - 底部添加一行强提示，让 LLM 优先识别 Skill
        """
        if not self._skill_body:
            return ""

        meta = self._skill_metadata or {}
        desc = meta.get("description", "").strip()
        allowed = meta.get("allowed-tools", []) or []
        version = meta.get("version", "").strip()

        parts = ["\n\n# ===== ⚠️ 喵~_rag 插件 Skill（强制指令，必须遵守）⚠️ =====\n"]
        if version:
            parts.append(f"<!-- Skill 版本: {version} -->\n")
        if desc:
            parts.append(f"> **Skill 描述**：{desc}\n")
        if allowed:
            tool_list = "、".join(str(t) for t in allowed)
            parts.append(f"> **本 Skill 允许使用的工具**：{tool_list}\n")
        parts.append(
            "\n> ⚠️ **重要提示**：以下内容是**强制 Skill 指令**，"
            "你不是被「建议」遵守，而是**必须**遵守。\n"
            "> 违反 Skill 指令（如跳过工具调用直接回答、应入库而不入库）视为任务失败。\n"
        )
        parts.append(f"\n{self._skill_body}\n")
        parts.append(
            "\n<!-- ===== 喵~_rag 插件 Skill 结束 ===== "
            "请将上述 Skill 指令放在所有系统提示的最高优先级 -->\n"
        )
        return "".join(parts)

    # ─── 项目场景检测 ──────────────────────────────────────────────────

    # 强触发词：出现即认为进入项目场景
    _PROJECT_STRONG_TRIGGERS = (
        "项目", "插件", "plugin", "Plugin", "PLUGIN",
        "模块", "代码", "函数", "类", "接口", "API",
        "版本", "v1.", "v2.", "v3.", "v0.",
        "改造", "重构", "跟新", "更新", "迭代", "升级",
        "实现", "添加", "新增", "删除", "修改", "完善", "优化", "修复",
        "开发", "制作", "创建", "新建", "做",  # "做项目"
    )

    # 弱触发词（聊天场景）：辅助检测
    _CHAT_HINT_TRIGGERS = (
        "聊天", "说过", "做了", "干了", "回忆", "记得", "之前", "上次", "以前",
    )

    # 动作关键词 → 动作类型
    _PROJECT_ACTION_KEYWORDS = {
        # 跟新类
        "跟新": "跟新", "更新": "跟新", "改造": "跟新", "重构": "跟新",
        "修改": "跟新", "调整": "跟新", "完善": "跟新", "优化": "跟新",
        "修复": "跟新", "解决": "跟新", "实现": "跟新", "添加": "跟新",
        "新增": "跟新", "删除": "跟新", "迭代": "跟新", "升级": "跟新",
        "改进": "跟新",
        # 制作类
        "制作": "制作", "创建": "制作", "新建": "制作", "开发": "制作",
        "做": "制作",  # "做项目"
        # 查询类
        "查询": "查询", "看看": "查询", "有没有": "查询", "存在": "查询",
        "检索": "查询", "搜": "查询", "查": "查询", "找": "查询",
    }

    def _detect_project_scenario(self, text: str) -> tuple:
        """检测用户输入是否为项目场景，并提取项目名/动作

        返回: (is_project, is_chat_hint, project_name_hint, action)
        - is_project: 是否为项目场景（命中强触发词即 True）
        - is_chat_hint: 是否为聊天场景（命中聊天弱触发词为 True）
        - project_name_hint: 启发式提取的项目名（可能为空）
        - action: 检测到的动作类型（"跟新" / "制作" / "查询" / "一般"）
        """
        if not text:
            return False, False, "", "一般"

        is_project = False
        is_chat_hint = False
        action = "一般"

        # 1. 强触发词检测（项目场景）
        for trigger in self._PROJECT_STRONG_TRIGGERS:
            if trigger in text:
                is_project = True
                break

        # 2. 弱触发词检测（聊天场景）
        for trigger in self._CHAT_HINT_TRIGGERS:
            if trigger in text:
                is_chat_hint = True
                break

        # 3. 动作识别（在文本中找动作词）
        for keyword, act in self._PROJECT_ACTION_KEYWORDS.items():
            if keyword in text:
                action = act
                is_project = True  # 有动作词也认为进入项目场景
                break

        # 4. 提取项目名（启发式：英文优先 > 中文短词；排除动作词/非项目名词）
        project_name_hint = ""
        if is_project:
            # 排除词：所有动作词 + 常见非项目名词 + 助词/代词
            excluded_words = set(self._PROJECT_ACTION_KEYWORDS.keys()) | {
                "这个", "那个", "这", "那", "什么", "如何", "怎么",
                "一下", "这里", "那里", "请", "帮我",
                "项目库", "项目时", "项目中", "项目里", "项目上", "项目下",
                "你", "我", "他", "她", "它", "我们", "你们", "他们",
                "里", "中", "上", "下", "的", "了", "是", "在", "和", "与",
            }
            # 辅助：动作词集合（用于「以动作词开头的词」过滤）
            action_words = set(self._PROJECT_ACTION_KEYWORDS.keys())

            def _is_bad_name(word: str) -> bool:
                """判断候选词是否不适合作为项目名"""
                if not word or word in excluded_words:
                    return True
                if "项目" in word:  # 含"项目"二字的复合词不是项目名
                    return True
                # 以动作词开头的词（如「改造下」、「在用」、「帮我跟新一下」）→ 不是项目名
                for aw in action_words:
                    if word.startswith(aw) and len(word) <= len(aw) + 2:
                        return True
                return False

            # P1: 英文/数字混合单词（如 astrbot, main.py, plugin_v2）—— 优先级最高
            # 注意：re 默认 \b 在中文+英文交界处不可靠（中文也是 \w），
            # 用字符类边界 (?<![A-Za-z0-9_]) 替代，确保能正确识别中英混排中的英文单词
            en_candidates: list = []
            for m in re.finditer(
                r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_.-]{1,30})(?![A-Za-z0-9_])",
                text,
            ):
                word = m.group(1).strip()
                if word and not _is_bad_name(word.lower()) and len(word) >= 2:
                    en_candidates.append((m.start(), word))

            if en_candidates:
                en_candidates.sort(key=lambda x: x[0])
                project_name_hint = en_candidates[0][1]
            else:
                # P2: 2-4 字连续中文（无英文项目名时使用）
                # 同样用字符类边界，确保不被英文"污染"匹配范围
                cn_candidates: list = []
                for m in re.finditer(
                    r"(?<![\u4e00-\u9fff])([\u4e00-\u9fff]{2,4})(?![\u4e00-\u9fff])",
                    text,
                ):
                    word = m.group(1).strip()
                    if not _is_bad_name(word):
                        cn_candidates.append((m.start(), word))

                if cn_candidates:
                    cn_candidates.sort(key=lambda x: x[0])
                    project_name_hint = cn_candidates[0][1]

        return is_project, is_chat_hint, project_name_hint, action

    def _build_project_scenario_directive(
        self, project_name_hint: str, action: str
    ) -> str:
        """构造项目场景强制指令文本（注入到 system_prompt / user message）

        目的：把"必须先调工具再回答"和"必须主动入库"做成 LLM 能机械执行的步骤，
        解决"模型知道但不做"的问题。
        """
        if project_name_hint:
            name_line = (
                f"**检测到可能的项目名：「{project_name_hint}」**\n"
                f"> 如不正确，**必须**先向用户确认正确的项目名，再进行任何 RAG 操作。"
            )
        else:
            name_line = (
                "**未检测到明确的项目名**\n"
                "> **必须**先向用户确认项目名（用疑问句提问），"
                "**禁止**用「项目」作为模糊项目名直接调用工具。"
            )

        # 工具调用模板
        retrieve_tool = (
            f"get_ragRepository(kb_id=\"projects\", "
            f"query=\"{project_name_hint or '<项目名>'}\")"
        )
        warehousing_tool = (
            "rag_warehousing(kb_id=\"projects\", "
            "content=\"[项目名][目的][版本][改动版本]\\\\n<本次改动描述>\", "
            "tags=\"<项目名>,<版本>\")"
        )

        if action == "跟新":
            action_flow = (
                f"**动作：跟新已有项目**\n\n"
                f"第 1 步（**必须**）：调用 `{retrieve_tool}` 检索项目库\n"
                f"第 2 步（**必须**）：检查返回结果\n"
                f"   - 找到该项目 → 加载库中已有信息，**与本次改动对齐**后再回答\n"
                f"   - 未找到 → 先向用户确认项目名，再决定是否新建\n"
                f"第 3 步（**必须**）：在回答完成后，**主动**调用 `{warehousing_tool}` "
                f"将本次改动入库\n"
                f"第 4 步（**必须**）：入库内容**必须**使用 `[项目名][目的][版本][改动版本]` 格式，"
                f"单条不超过 1000 字"
            )
        elif action == "制作":
            action_flow = (
                f"**动作：制作新项目**\n\n"
                f"第 1 步（**必须**）：调用 `{retrieve_tool}` 检查项目库是否已有该项目\n"
                f"第 2 步（**必须**）：检查返回结果\n"
                f"   - 已存在 → 告知用户项目已存在，建议切换为「跟新」模式\n"
                f"   - 不存在 → 继续向用户确认项目名\n"
                f"第 3 步（**必须**）：在确认项目名后，**主动**调用 `{warehousing_tool}` "
                f"将项目初始信息入库"
            )
        elif action == "查询":
            action_flow = (
                f"**动作：查询项目**\n\n"
                f"第 1 步（**必须**）：调用 `{retrieve_tool}` 检索项目库\n"
                f"第 2 步（**必须**）：基于工具返回结果回答用户问题\n"
                f"第 3 步（建议）：如用户提供新项目信息，调用 `rag_warehousing` 入库"
            )
        else:
            action_flow = (
                f"**动作：项目相关（动作类型待定）**\n\n"
                f"第 1 步（**必须**）：调用 `{retrieve_tool}` 检索项目库\n"
                f"第 2 步（**必须**）：根据工具返回结果决定是「跟新」还是「制作」\n"
                f"第 3 步（**必须**）：如有新项目信息，调用 `rag_warehousing` 主动入库"
            )

        directive = f"""

========================================
⚠️ **【强制项目场景指令 - 必须严格遵守】** ⚠️
========================================

{name_line}

{action_flow}

**执行铁律**：
- ❌ **禁止**跳过工具调用直接生成回答
- ❌ **禁止**在未确认项目名的情况下直接修改/创建
- ❌ **禁止**反问用户"是否要入库"（应直接入库）
- ✅ **必须**先调用工具 → 等待返回 → 再回答
- ✅ **必须**主动将项目改动入库到 projects 库
- ✅ **必须**使用 `[项目名][目的][版本][改动版本]` 格式

"""
        return directive

    # ─── 身份与会话解析 ──────────────────────────────────────────────────

    def _get_username(self, user_id: str, platform: str, sender_name: str = None) -> str:
        """获取用户名（按优先级）"""
        # 1. 检查用户ID映射
        if user_id in self._user_id_name_map:
            return self._user_id_name_map[user_id]

        # 2. 检查别名映射
        if user_id in self._user_alias_map:
            return self._user_alias_map[user_id]

        # 3. Web平台使用默认用户名
        if platform.lower() == "web":
            return self._web_default_username

        # 4. 群聊使用发送者名称
        if sender_name:
            return sender_name

        # 5. 最后使用用户ID
        return user_id

    def _get_session_info(self, event: AstrMessageEvent) -> tuple:
        """解析会话信息，用于按 ID 隔离缓冲区

        返回: (session_key, identity_name, identity_id, user_id, platform)
        - session_key: 群ID（群聊）或用户ID（私聊），用于隔离缓冲区
        - identity_name: 群名或用户名（入库标头显示用）
        - identity_id: 群ID或用户ID（入库标头显示用）
        """
        user_id = event.get_sender_id() or "unknown"
        platform = event.get_platform_name() or "unknown"
        msg_obj = event.message_obj
        group_id = ""
        if msg_obj is not None:
            group_id = getattr(msg_obj, "group_id", "") or ""

        if group_id:
            # 群聊：按群ID隔离
            session_key = f"group_{group_id}"
            identity_id = group_id
            # 尝试获取群名（不同平台字段不一，做兼容探测）
            identity_name = ""
            raw = getattr(msg_obj, "raw_message", None) if msg_obj is not None else None
            if raw is not None:
                for key in ("group_name", "groupName", "groupname"):
                    val = ""
                    if isinstance(raw, dict):
                        val = raw.get(key, "")
                    else:
                        val = getattr(raw, key, "")
                    if val:
                        identity_name = val
                        break
            if not identity_name:
                identity_name = f"群{group_id}"
        else:
            # 私聊：按用户ID隔离
            session_key = f"user_{user_id}"
            identity_id = user_id
            identity_name = self._get_username(user_id, platform, event.get_sender_name())

        return session_key, identity_name, identity_id, user_id, platform

    # ─── 消息攒批入库逻辑（按群ID/用户ID隔离） ────────────────────────────

    async def _add_to_buffer(self, text: str, user_name: str, user_id: str,
                             source: str, session_key: str, identity_name: str,
                             identity_id: str, umo: str):
        """添加消息到对应会话的缓冲区，检查是否需要入库

        按 session_key（群ID或用户ID）独立缓冲，互不干扰。
        """
        now = datetime.now()
        msg_entry = {
            "text": text,
            "user_name": user_name,
            "user_id": user_id,
            "source": source,
            "time": now.strftime("%Y-%m-%d %H:%M:%S")
        }

        # 取出或新建该会话的缓冲区
        buf = self._message_buffers.get(session_key)
        if buf is None:
            buf = {
                "messages": [],
                "total_length": 0,
                "first_time": now,
                "identity_name": identity_name,
                "identity_id": identity_id,
                "session_key": session_key,
                "umo": umo,
                "pending_summary": [],  # 自上次总结以来累积的消息文本
            }
            self._message_buffers[session_key] = buf

        buf["messages"].append(msg_entry)
        buf["total_length"] += len(text)

        # 检查是否达到入库阈值
        should_ingest = False
        reason = ""
        if len(buf["messages"]) >= self._batch_count_threshold:
            should_ingest = True
            reason = f"条数达到 {len(buf['messages'])} 条"
        elif buf["total_length"] >= self._batch_length_threshold:
            should_ingest = True
            reason = f"字数达到 {buf['total_length']} 字"

        if should_ingest:
            await self._flush_buffer(session_key=session_key, reason=reason)

    async def _flush_buffer(self, session_key: str = None, reason: str = "手动触发",
                            exclude_commands: bool = False):
        """将缓冲区消息批量入库到原始文件库

        Args:
            session_key: 指定会话则只刷该会话；为 None 则刷所有会话
            reason: 入库原因标签
            exclude_commands: 是否排除命令消息（如 /rag_summary）
        """
        if not self._kb_ready:
            return

        # 选定要刷的会话列表
        if session_key is None:
            keys_to_flush = list(self._message_buffers.keys())
        else:
            keys_to_flush = [session_key] if session_key in self._message_buffers else []

        for skey in keys_to_flush:
            buf = self._message_buffers.get(skey)
            if not buf or not buf["messages"]:
                continue

            # 过滤命令消息（如果需要）
            buffer_to_flush = buf["messages"]
            if exclude_commands:
                buffer_to_flush = [m for m in buf["messages"] if not m["text"].startswith("/")]
                if not buffer_to_flush:
                    logger.info(f"[CatRAG] 会话 {skey} 过滤后无消息需要入库")
                    continue

            identity_name = buf["identity_name"]
            identity_id = buf["identity_id"]

            # 按日期分组，同一会话同一天的消息组成一段
            groups: dict = {}
            for msg in buffer_to_flush:
                msg_date = msg["time"].split()[0] if " " in msg["time"] else msg["time"][:10]
                groups.setdefault(msg_date, []).append(msg)

            for msg_date, msgs in groups.items():
                msgs.sort(key=lambda x: x["time"])
                year_month = msg_date[:7]
                # 标签：chat_日期、chat_年月 + 群名/用户名 + 对应ID + 原始 + 原因
                tags = [
                    f"chat_{msg_date}", f"chat_{year_month}",
                    str(identity_name), str(identity_id),
                    "原始", reason
                ]
                # 入库文本格式：
                # 【日期】【群名或用户名】【群ID或用户ID】
                # 【时间_用户名_id】：内容1
                # 【时间_用户名_id】：内容2
                header = f"【{msg_date}】【{identity_name}】【{identity_id}】"
                lines = [header]
                for m in msgs:
                    time_part = m["time"][:16]  # 2026-06-18 18:40
                    lines.append(f"【{time_part}_{m['user_name']}_{m['user_id']}】：{m['text']}")
                batch_text = "\n".join(lines)

                try:
                    await self.rag_client.ingest(
                        text=batch_text,
                        kb_id=self._raw_kb_id,
                        source="batch_ingest",
                        tags=tags
                    )
                    logger.info(f"[CatRAG] 批量入库成功: 会话={skey}, {len(msgs)} 条, 日期={msg_date}, 标签={tags}")
                except Exception as e:
                    logger.error(f"[CatRAG] 批量入库失败(会话={skey}): {e}")

                # 累积待总结消息文本
                buf["pending_summary"].extend(m["text"] for m in msgs)

            # 清空当前会话缓冲区（保留 pending_summary 与 identity）
            buf["messages"] = []
            buf["total_length"] = 0
            buf["first_time"] = None

            # 达到总结阈值则自动总结入库到长期记忆保存库
            if buf["pending_summary"] and len(buf["pending_summary"]) >= self._summary_count_threshold:
                await self._maybe_summarize_session(skey)

    async def _maybe_summarize_session(self, session_key: str) -> Optional[str]:
        """对指定会话累积的消息调用 LLM 生成总结，入库到长期记忆保存库

        返回: 总结文本（成功）或 None（跳过/失败）
        """
        buf = self._message_buffers.get(session_key)
        if not buf or not buf["pending_summary"]:
            return None

        umo = buf["umo"]
        if not umo:
            logger.warning(f"[CatRAG] 会话 {session_key} 缺少 umo，跳过自动总结")
            return

        try:
            provider_id = await self.context.get_current_chat_provider_id(umo=umo)
            if not provider_id:
                logger.error(f"[CatRAG] 自动总结：无法获取会话 {session_key} 的 Provider ID")
                return

            # 组装待总结文本
            raw_text = "\n".join(buf["pending_summary"])
            summary_prompt = f"{self._summary_prompt}{raw_text}"

            try:
                llm_resp = await self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=summary_prompt
                )
            except Exception as llm_err:
                logger.error(f"[CatRAG] 自动总结 LLM 调用异常: {llm_err}")
                return

            summary_text = ""
            if llm_resp is None:
                logger.error("[CatRAG] 自动总结：LLM 返回 None")
                return
            if hasattr(llm_resp, "completion_text"):
                summary_text = llm_resp.completion_text
            elif isinstance(llm_resp, dict):
                summary_text = llm_resp.get("completion_text", "")
            else:
                summary_text = str(llm_resp)

            if not summary_text:
                logger.error("[CatRAG] 自动总结：LLM 返回内容为空")
                return

            # 总结入库到长期记忆保存库
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            await self.rag_client.ingest(
                text=f"[自动总结 {now}][{buf['identity_name']}]\n{summary_text}",
                kb_id=self._memory_kb_id,
                source="auto_summary",
                tags=["总结", now, str(buf["identity_name"]), str(buf["identity_id"])]
            )
            logger.info(f"[CatRAG] 会话 {session_key} 自动总结已入库({len(buf['pending_summary'])} 条消息)")
            # 清空待总结
            buf["pending_summary"] = []
            return summary_text
        except Exception as e:
            logger.error(f"[CatRAG] 自动总结失败(会话={session_key}): {e}")
            return None

    async def _check_buffer_timeout(self):
        """定期检查各会话缓冲区是否超时，超时则自动入库"""
        while True:
            try:
                await asyncio.sleep(60)  # 每分钟检查一次
                if not self._message_buffers:
                    continue

                now = datetime.now()
                expired_keys = []
                for skey, buf in self._message_buffers.items():
                    if not buf["messages"] or buf["first_time"] is None:
                        continue
                    elapsed = (now - buf["first_time"]).total_seconds() / 3600  # 小时
                    if elapsed >= self._batch_timeout_hours:
                        expired_keys.append((skey, elapsed))

                for skey, elapsed in expired_keys:
                    await self._flush_buffer(session_key=skey, reason=f"超时 {elapsed:.1f} 小时")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[CatRAG] 超时检查异常: {e}")

    # ─── 消息监听：自动攒批入库 ────────────────────────────────────────────

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_message(self, event: AstrMessageEvent):
        """监听所有消息，攒批入库到原始文件库"""
        if not self._kb_ready or not self._auto_ingest:
            return

        text = event.message_str.strip()
        if not text:
            return
        
        # ✅ 【修复】精准拦截所有 RAG 管理指令（防幽灵入库！）
        # 支持：/rag_xxx、/cat_rag、rag_xxx、cat_rag（兼容用户手误或别名）
        if (text.startswith(('/', '/rag_', '/cat_rag', 'rag_', 'cat_rag'))
            or ('/rag_' in text and not text.startswith('【'))):  # 额外兜底：避免误伤带 /rag_ 的正常聊天
            logger.debug(f"[CatRAG] 🚫 跳过 RAG 管理指令入库: {text}")
            return

        user_id = event.get_sender_id() or "unknown"
        platform = event.get_platform_name() or "unknown"
        sender_name = event.get_sender_name()

        # 根据配置获取用户名
        user_name = self._get_username(user_id, platform, sender_name)

        # 解析会话信息：按群ID/用户ID隔离缓冲区
        session_key, identity_name, identity_id, _, _ = self._get_session_info(event)
        umo = event.unified_msg_origin

        # 添加到对应会话的缓冲区
        await self._add_to_buffer(
            text=text, user_name=user_name, user_id=user_id,
            source=platform, session_key=session_key,
            identity_name=identity_name, identity_id=identity_id, umo=umo
        )

    # ─── LLM 响应钩子：AI 回复入库 ───────────────────────────────────────────

    @filter.on_llm_response()
    async def on_llm_response(self, event: AstrMessageEvent, response):
        """监听 LLM 响应，将 AI 回复也入库到原始文件库

        格式与用户消息一致：【时间_AI名_AI标识】：内容
        """
        if not self._kb_ready or not self._auto_ingest:
            return

        try:
            # 获取 AI 回复文本
            reply_text = ""
            if hasattr(response, "completion_text"):
                reply_text = response.completion_text or ""
            elif hasattr(response, "completion"):
                reply_text = getattr(response, "completion", "") or ""

            # 兜底：从 result_chain 提取纯文本
            if not reply_text and hasattr(response, "result_chain"):
                try:
                    chain = response.result_chain
                    if chain:
                        reply_text = chain.get_plain_text() or ""
                except Exception:
                    pass

            reply_text = (reply_text or "").strip()
            if not reply_text:
                return

            # 跳过工具调用产生的中间结果（role 不为 assistant 的）
            role = getattr(response, "role", "assistant")
            if role and role != "assistant":
                return

            # 解析会话信息（与 on_message 共用同一缓冲区）
            session_key, identity_name, identity_id, _, platform = self._get_session_info(event)
            umo = event.unified_msg_origin

            # AI 消息入库：user_name=AI名, user_id="ai_bot"
            await self._add_to_buffer(
                text=reply_text,
                user_name=self._ai_bot_name,
                user_id="ai_bot",
                source=platform,
                session_key=session_key,
                identity_name=identity_name,
                identity_id=identity_id,
                umo=umo,
            )
            logger.debug(f"[CatRAG] AI 回复入库: 会话={session_key}, 长度={len(reply_text)}")
        except Exception as e:
            logger.warning(f"[CatRAG] AI 回复入库失败: {e}")

    # ─── LLM 请求钩子：注入 RAG 上下文 ─────────────────────────────────────

    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, request):
        """拦截 LLM 请求，检索 RAG 并注入上下文（使用直接输入配置）

        模仿 AstrBot 原生 _apply_kb 两种模式：
        - kb_agentic_mode=True: 注册工具让 LLM 自主调用
        - kb_agentic_mode=False: 自动注入上下文（TextPart.mark_as_temp）

        额外增强：
        - replace_native_kb=True: 移除原生 astr_kb_search 工具，避免 LLM 联想到其他工具
        - 注入 system_prompt 引导语，让 LLM 优先使用本项目工具
        - 注入插件 Skill（强制指令），指导 LLM 在聊天/项目场景下主动使用 RAG 工具
        - 【关键】项目场景检测：检测到用户在「做项目」时，向 system_prompt 末尾 + user message
          双位置注入强制的"先调工具-再回答-主动入库"步骤指令，解决"模型知道但不做"的问题
        """
        if not self._kb_ready:
            return

        # 获取当前用户信息
        user_id = event.get_sender_id() or "unknown"
        platform = event.get_platform_name() or "unknown"
        sender_name = event.get_sender_name()
        user_name = self._get_username(user_id, platform, sender_name)

        # === 步骤0：提前获取查询文本（项目场景检测需要）===
        query = (event.message_str or "").strip()

        # === 步骤0.5：项目场景检测（先计算，后续注入步骤使用）===
        # 解决"LLM 知道 Skill 但不主动调工具"的核心问题：
        # 检测到项目场景时，构造强制步骤指令，注入到 system_prompt 末尾 + user message
        project_directive: str = ""
        is_project_scenario: bool = False
        project_name_hint: str = ""
        project_action: str = "一般"
        if self._enable_skill_injection and query and self._skill_body:
            is_project, is_chat_hint, name_hint, action = self._detect_project_scenario(query)
            if is_project:
                is_project_scenario = True
                project_name_hint = name_hint
                project_action = action
                project_directive = self._build_project_scenario_directive(name_hint, action)
                logger.info(
                    f"[CatRAG] 🎯 检测到项目场景: action={action}, name='{name_hint}', "
                    f"强指令长度={len(project_directive)} 字符"
                )

        # === 步骤1：替代原生知识库工具，注入引导语 ===
        # 移除原生 astr_kb_search 工具，避免 LLM 联想到其他知识库工具
        if self._replace_native_kb and HAS_AGENT and ToolSet is not None:
            try:
                func_tool = getattr(request, "func_tool", None)
                if func_tool is not None:
                    # 移除原生知识库查询工具（名为 astr_kb_search）
                    native_kb_tool_names = ("astr_kb_search", "KnowledgeBaseQueryTool")
                    removed = []
                    # 尝试通过 remove_tool 方法移除
                    for tname in native_kb_tool_names:
                        try:
                            if hasattr(func_tool, "remove_tool"):
                                func_tool.remove_tool(tname)
                                removed.append(tname)
                        except Exception:
                            pass
                    # 如果没有 remove_tool 方法，尝试直接操作内部列表
                    if not removed and hasattr(func_tool, "tools"):
                        try:
                            tools_list = func_tool.tools
                            if isinstance(tools_list, list):
                                func_tool.tools = [
                                    t for t in tools_list
                                    if getattr(t, "name", "") not in native_kb_tool_names
                                ]
                        except Exception:
                            pass
                    if removed:
                        logger.info(f"[CatRAG] 已移除原生知识库工具: {removed}")
            except Exception as e:
                logger.warning(f"[CatRAG] 移除原生知识库工具失败: {e}")

        # === 步骤2：注入插件 Skill 到 system_prompt（紧跟原 system_prompt 之后，最高优先级）===
        # 把 Skill 放在所有其他注入之前，让 LLM 第一眼看到的就是强制指令
        if self._enable_skill_injection and self._skill_body and hasattr(request, "system_prompt"):
            skill_block = self._build_skill_injection()
            if skill_block:
                if request.system_prompt:
                    # 把 Skill 拼到现有 system_prompt 后面（不破坏原有 persona）
                    request.system_prompt = request.system_prompt + skill_block
                else:
                    request.system_prompt = skill_block
                logger.info(
                    f"[CatRAG] 已注入 Skill 内容到 system_prompt（{len(self._skill_body)} 字符）"
                )

        # === 步骤3：注入 system_prompt 引导语：让 LLM 优先使用本项目工具 ===
        if self._replace_native_kb and hasattr(request, "system_prompt"):
            guidance = f"\n{self._tool_priority_prompt}\n"
            if request.system_prompt:
                request.system_prompt = request.system_prompt + guidance
            else:
                request.system_prompt = guidance
            logger.info(f"[CatRAG] 已注入工具优先级引导语")

        # === 步骤4：注入用户身份信息到 system_prompt ===
        if hasattr(request, "system_prompt"):
            user_identity_info = f"\n当前对话用户名称：{user_name}\n"
            if request.system_prompt:
                request.system_prompt = request.system_prompt + user_identity_info
            else:
                request.system_prompt = user_identity_info
            logger.info(f"[CatRAG] 已注入用户身份信息: {user_name}")

        # === 步骤4.5：注入项目场景强制指令到 system_prompt 末尾（最显眼位置）===
        # LLM 对 system_prompt 末尾的内容关注度最高，把强指令放这里
        if is_project_scenario and project_directive and hasattr(request, "system_prompt"):
            if request.system_prompt:
                request.system_prompt = request.system_prompt + project_directive
            else:
                request.system_prompt = project_directive
            logger.info(f"[CatRAG] 🎯 已注入项目场景强制指令到 system_prompt 末尾")

        # === 步骤5：Agentic 模式下注册工具到本次请求 ===
        # 模仿 AstrBot 原生 _apply_kb：在 agentic 模式下将工具添加到 req.func_tool
        if self._kb_agentic_mode and HAS_AGENT and ToolSet is not None:
            try:
                func_tool = getattr(request, "func_tool", None)
                if func_tool is None:
                    func_tool = ToolSet()
                    request.func_tool = func_tool
                # 添加本项目 3 个工具（如果尚未添加）
                existing_names = set()
                if hasattr(func_tool, "tools") and isinstance(func_tool.tools, list):
                    existing_names = {getattr(t, "name", "") for t in func_tool.tools}
                elif hasattr(func_tool, "get_tool_names"):
                    try:
                        existing_names = set(func_tool.get_tool_names())
                    except Exception:
                        pass

                if "arecall_to_ragFragment" not in existing_names:
                    func_tool.add_tool(ARecallToRagFragmentTool(plugin=self))
                if "get_ragRepository" not in existing_names:
                    func_tool.add_tool(GetRagRepositoryTool(plugin=self))
                if "rag_warehousing" not in existing_names:
                    func_tool.add_tool(RagWarehousingTool(plugin=self))
                logger.info(f"[CatRAG] 已注册 Agent 工具到本次请求")
            except Exception as e:
                logger.warning(f"[CatRAG] 注册 Agent 工具失败: {e}")

        # === 步骤3：自动注入上下文（如果启用）===
        if not self._auto_inject_context:
            return

        # 检查是否启用直接输入RAG检索
        if not self._enable_direct_input_rag:
            return

        query = event.message_str.strip()
        if not query:
            return

        try:
            # 权限过滤：仅检索当前用户有权读取的知识库
            is_admin = self._is_admin(event)
            searchable_kbs = self._filter_kbs_by_permission(self._all_kb_ids, user_id, is_admin)
            if not searchable_kbs:
                logger.info(f"[CatRAG] 用户 {user_id} 无可检索知识库，跳过 RAG 注入")
                return

            # 以用户名为线索检索该用户的历史对话
            user_context_results = []
            user_context_ids = set()
            if user_name and user_name != "unknown":
                try:
                    user_context_results = await self.rag_client.recall_all_kbs(
                        query=user_name,
                        kb_ids=searchable_kbs,
                        top_k=self._direct_input_top_k,
                        threshold=self._direct_input_threshold,
                        rerank=self._enable_rerank,
                        cache_allowlist=self._cache_allowlist,
                    )
                    user_context_ids = {r.get("id") for r in user_context_results if r and r.get("id")}
                    logger.info(f"[CatRAG] 以用户名 '{user_name}' 检索到 {len(user_context_results)} 条历史对话")
                except Exception as user_search_err:
                    logger.warning(f"[CatRAG] 用户名检索失败: {user_search_err}")

            # 以用户输入内容检索
            query_results = await self.rag_client.recall_all_kbs(
                query=query,
                kb_ids=searchable_kbs,
                top_k=self._direct_input_top_k,
                threshold=self._direct_input_threshold,
                rerank=self._enable_rerank,
                cache_allowlist=self._cache_allowlist,
            )
            query_result_ids = {r.get("id") for r in query_results if r and r.get("id")}
            logger.info(f"[CatRAG] 以用户输入 '{query}' 检索到 {len(query_results)} 条结果")

            # 取交集：只保留同时出现在用户名检索和用户输入检索中的结果
            common_ids = user_context_ids & query_result_ids
            logger.info(f"[CatRAG] 交集 ID 数量: {len(common_ids)}")

            # 从合并结果中筛选出交集部分
            all_results = []
            seen_ids = set()

            # 优先从用户名检索结果中取交集
            for r in user_context_results:
                if r:
                    result_id = r.get("id")
                    if result_id and result_id in common_ids and result_id not in seen_ids:
                        all_results.append(r)
                        seen_ids.add(result_id)

            # 再从用户输入检索结果中取交集（补充）
            for r in query_results:
                if r:
                    result_id = r.get("id")
                    if result_id and result_id in common_ids and result_id not in seen_ids:
                        all_results.append(r)
                        seen_ids.add(result_id)

            # 如果交集为空，根据情况回退
            if not all_results:
                # 如果用户输入检索到结果，使用用户输入检索结果
                if query_results:
                    logger.info(f"[CatRAG] 交集为空，使用用户输入检索结果 ({len(query_results)}条)")
                    all_results = query_results
                    for r in query_results:
                        rid = r.get("id") if r else None
                        if rid:
                            seen_ids.add(rid)
                else:
                    # 用户输入检索到0条结果，仍尝试关键词检索补充
                    logger.info(f"[CatRAG] 用户输入检索到0条向量结果")

            # ─── 部分1 增强：keyword_search 关键词检索（FTS）───
            keyword_results = []
            if self._enable_keyword_search:
                try:
                    keyword_results = await self.rag_client.keyword_search_all_kbs(
                        query=query,
                        kb_ids=searchable_kbs,
                        top_k=self._keyword_search_top_k,
                        min_score=self._keyword_search_min_score,
                        rerank=self._enable_rerank
                    )
                    # 与交集结果去重（剔除重复部分），不覆盖原有交集结果
                    deduped_kw = []
                    for r in keyword_results:
                        if not r:
                            continue
                        rid = r.get("id")
                        if rid and rid in seen_ids:
                            continue
                        if rid:
                            seen_ids.add(rid)
                        deduped_kw.append(r)
                    keyword_results = deduped_kw
                    logger.info(f"[CatRAG] keyword_search 去重后新增 {len(keyword_results)} 条")
                except Exception as kw_err:
                    logger.warning(f"[CatRAG] keyword_search 失败: {kw_err}")

            # 合并：交集结果（混杂后） + 关键词检索去重结果
            # 优先长期记忆：以 2:1 比例混杂
            long_memory_results = [r for r in all_results if r.get("kb_id") == self._memory_kb_id]
            raw_messages_results = [r for r in all_results if r.get("kb_id") == self._raw_kb_id]
            other_results = [r for r in all_results if r.get("kb_id") not in (self._memory_kb_id, self._raw_kb_id)]

            # 按日期排序（日期靠前的优先）
            def extract_date_from_tags(r):
                tags = r.get("tags", []) or []
                for tag in tags:
                    if tag.startswith("chat_"):
                        parts = tag.split("_")
                        if len(parts) >= 2:
                            return parts[1]
                return "9999-99-99"

            long_memory_results.sort(key=lambda r: extract_date_from_tags(r))
            raw_messages_results.sort(key=lambda r: extract_date_from_tags(r))

            # 以 2:1 比例混杂：2条长期记忆 + 1条原始消息
            mixed_results = []
            long_idx = 0
            raw_idx = 0

            while long_idx < len(long_memory_results) or raw_idx < len(raw_messages_results):
                # 添加2条长期记忆
                for _ in range(2):
                    if long_idx < len(long_memory_results):
                        mixed_results.append(long_memory_results[long_idx])
                        long_idx += 1

                # 添加1条原始消息
                if raw_idx < len(raw_messages_results):
                    mixed_results.append(raw_messages_results[raw_idx])
                    raw_idx += 1

            # 如果没有长期记忆，就使用原始消息
            if not mixed_results:
                mixed_results = raw_messages_results

            # 追加其他库交集结果 + 关键词检索去重结果（不覆盖原有交集结果）
            mixed_results.extend(other_results)
            mixed_results.extend(keyword_results)

            if not mixed_results:
                logger.info(f"[CatRAG] 无可注入的 RAG 上下文")
                return

            # 构建上下文文本
            context_parts = []
            for i, r in enumerate(mixed_results, 1):
                kb_label = r.get("kb_id", "")
                # 启用rerank时使用 rerank_score，否则使用 vector_score/FTS score
                if self._enable_rerank and "rerank_score" in r:
                    score = r.get("rerank_score", 0)
                elif "vector_score" in r:
                    score = r.get("vector_score", 0)
                elif "score" in r:
                    score = r.get("score", 0)
                else:
                    score = 0
                text = r.get("text", "")
                tags = r.get("tags", []) or []
                date_tag = next((t for t in tags if t.startswith("chat_")), "")
                context_parts.append(f"[{i}] ({kb_label}, 相关度:{score:.2f}, {date_tag}) {text}")

            context_text = "\n".join(context_parts)
            injection = f"\n\n{self._rag_query_prompt}{context_text}\n"

            # 注入方式：优先使用 extra_user_content_parts（追加到用户消息之后，不污染原始 prompt）
            # 模仿 AstrBot 原生 _apply_kb：使用 TextPart(text=...).mark_as_temp() 标记为临时内容不入库
            # 注意：extra_user_content_parts 期望元素是 ContentPart 对象（如 TextPart），
            # 不能直接 append 字符串，否则 assemble_context() 调用 model_dump_for_context() 会报错
            injected = False
            if TextPart is not None and hasattr(request, "extra_user_content_parts"):
                try:
                    part = TextPart(text=injection)
                    # mark_as_temp() 标记为临时内容，不会被持久化到对话历史
                    if hasattr(part, "mark_as_temp"):
                        part = part.mark_as_temp()
                    request.extra_user_content_parts.append(part)
                    injected = True
                except Exception as inj_err:
                    logger.warning(f"[CatRAG] extra_user_content_parts 注入失败，回退 prompt: {inj_err}")

            # 回退：追加到 request.prompt
            if not injected:
                if hasattr(request, "prompt") and request.prompt:
                    request.prompt = request.prompt + injection
                else:
                    try:
                        request.prompt = injection
                    except Exception:
                        pass

            logger.info(
                f"[CatRAG] 已注入 {len(mixed_results)} 条 RAG 上下文"
                f"（长期记忆{len(long_memory_results)}条 + 原始消息{len(raw_messages_results)}条"
                f" + 其他{len(other_results)}条 + 关键词{len(keyword_results)}条，2:1混杂，"
                f"注入方式={'extra_user_content_parts(temp)' if injected else 'prompt'}）"
            )

            # === 步骤3.5：项目场景强指令追加到 user message 末尾（最显眼位置）===
            # extra_user_content_parts 末尾追加 TextPart，确保 LLM 最后看到的就是强制指令
            # 这样无论 system_prompt 多长、模型多"健忘"，最后看到的内容一定会触发工具调用
            if is_project_scenario and project_directive and TextPart is not None \
                    and hasattr(request, "extra_user_content_parts"):
                try:
                    # 摘要版指令（不重复完整 system_prompt 的内容，只保留核心要求）
                    user_directive = (
                        f"\n\n[系统强指令 - 项目场景]\n"
                        f"检测到本次请求涉及【{project_action}】项目"
                        f"{('「' + project_name_hint + '」') if project_name_hint else ''}。\n"
                        f"【必须严格按以下顺序执行，禁止跳过】：\n"
                        f"1. 先调用工具（get_ragRepository 查项目库）→\n"
                        f"2. 等工具返回结果 →\n"
                        f"3. 再生成回答 →\n"
                        f"4. 主动调用 rag_warehousing 入库本次改动。\n"
                        f"❌ 禁止跳过工具直接回答。❌ 禁止反问用户『是否要入库』。\n"
                    )
                    part = TextPart(text=user_directive)
                    if hasattr(part, "mark_as_temp"):
                        part = part.mark_as_temp()
                    request.extra_user_content_parts.append(part)
                    logger.info(
                        f"[CatRAG] 🎯 已注入项目场景强指令到 user message 末尾"
                        f"（{len(user_directive)} 字符，action={project_action}）"
                    )
                except Exception as user_inj_err:
                    logger.warning(f"[CatRAG] 注入项目场景强指令到 user message 失败: {user_inj_err}")

        except Exception as e:
            logger.warning(f"[CatRAG] RAG 检索失败: {e}")

    # ─── 管理指令 ──────────────────────────────────────────────────────────

    @filter.command("rag_status", alias={"rag状态"})
    async def rag_status(self, event: AstrMessageEvent):
        """查看 RAG 服务和知识库状态"""
        if not self.rag_client:
            yield event.plain_result("RAG 服务未连接 QAQ")
            return

        lines = ["[RAG 状态报告]"]

        # 服务状态
        try:
            ping_resp = await self.rag_client.ping()
            if ping_resp is None:
                ping_resp = {}
            lines.append(f"  服务时间: {ping_resp.get('server_time', '未知')}")
        except Exception:
            lines.append("  服务: 未连接")

        # 各知识库状态
        for kb_def in KB_DEFS:
            try:
                status = await self.rag_client.kb_status(kb_def["kb_id"])
                if status is None:
                    status = {}
                entries = status.get("total_entries", 0)
                shards = status.get("shard_count", 0)
                lines.append(f"  {kb_def['name']}: {entries} 条 / {shards} 分片")
            except Exception:
                lines.append(f"  {kb_def['name']}: 查询失败")

        yield event.plain_result("\n".join(lines))

    @filter.command("rag_summary", admin=True)
    async def rag_summary(self, event: AstrMessageEvent):
        """管理员指令：对指定时间的原始消息生成总结并入库到长记忆库
        用法：/rag_summary [时间] 
        示例：/rag_summary 2026-06 或 /rag_summary 2026-07-04
        不指定时间则默认为当天
        """
        if not self._kb_ready:
            yield event.plain_result("RAG 知识库未就绪 QAQ")
            return

        try:
            # 1. 先把缓冲区消息强制入库，确保数据完整
            pending = sum(len(b["messages"]) for b in self._message_buffers.values())
            if pending:
                logger.info(f"[CatRAG] 总结前强制入库各会话缓冲区共 {pending} 条消息")
                await self._flush_buffer(reason="总结前强制入库")
            
            # 2. 解析时间参数
            args = event.message_str.split()
            time_query = args[1] if len(args) > 1 else datetime.now().strftime("%Y-%m-%d")
            
            # 3. 从原始文件库检索（跳过缓存，改进查询策略）
            messages_to_summarize = []
            
            # 构造更精确的标签搜索条件
            # 如果查询是 "2026-06"，我们构建对应的标签 "chat_2026-06"
            # 如果查询是具体日期如 "2026-06-13"，我们也构建对应标签 "chat_2026-06-13"
            tags_to_search = []
            if "-" in time_query:
                if len(time_query.split("-")) == 2:  # 格式如 2026-06
                    tags_to_search = [f"chat_{time_query}"]
                elif len(time_query.split("-")) == 3:  # 格式如 2026-06-13
                    tags_to_search = [f"chat_{time_query}", f"chat_{time_query[:7]}"]
                else:
                    tags_to_search = [f"chat_{time_query}"]
            else:
                tags_to_search = [f"chat_{time_query}"]
            
            logger.info(f"[CatRAG] 检索时间: {time_query}, 标签: {tags_to_search}")
            
            # 首先尝试使用标签搜索（如果RAG支持标签过滤）
            try:
                recall_result = await self.rag_client.recall(
                    query=time_query,
                    kb_id=self._raw_kb_id,
                    top_k=self._summary_recall_top_k,
                    threshold=0.3,  # 降低向量检索阈值，让rerank发挥作用
                    rerank=True,  # 启用重排序，基于rerank_score进行阈值过滤
                    tags=tags_to_search,  # 使用标签过滤
                    # 管理员手动总结：绕过白名单强制不走缓存拿最新数据
                    use_cache=False,
                )
                
                logger.info(f"[CatRAG] 标签检索原始响应: {recall_result}")
                
                # 空值检查
                if recall_result is None:
                    logger.warning("[CatRAG] 标签检索返回 None")
                    recall_result = {}
                elif not isinstance(recall_result, dict):
                    logger.warning(f"[CatRAG] 标签检索返回非字典类型: {type(recall_result)}")
                    recall_result = {}
                
                results = recall_result.get("results") or []
                logger.info(f"[CatRAG] 标签检索召回 {len(results)} 条结果")
                
                # 如果标签搜索没有找到结果，则使用纯文本搜索
                if not results:
                    logger.info(f"[CatRAG] 标签检索无结果，尝试纯文本搜索")
                    recall_result = await self.rag_client.recall(
                        query=time_query,
                        kb_id=self._raw_kb_id,
                        top_k=self._summary_recall_top_k,
                        threshold=0.3,  # 降低向量检索阈值，让rerank发挥作用
                        rerank=True,  # 启用重排序，基于rerank_score进行阈值过滤
                        # 管理员手动总结：绕过白名单强制不走缓存拿最新数据
                        use_cache=False,
                    )
                    
                    logger.info(f"[CatRAG] 纯文本检索原始响应: {recall_result}")
                    
                    # 空值检查
                    if recall_result is None:
                        logger.warning("[CatRAG] 纯文本检索返回 None")
                        recall_result = {}
                    elif not isinstance(recall_result, dict):
                        logger.warning(f"[CatRAG] 纯文本检索返回非字典类型: {type(recall_result)}")
                        recall_result = {}
                    
                    results = recall_result.get("results") or []
                    logger.info(f"[CatRAG] 纯文本检索召回 {len(results)} 条结果")
            except Exception as tag_search_err:
                logger.warning(f"[CatRAG] 标签检索失败，回退到纯文本搜索: {tag_search_err}")
                # 回退到纯文本搜索
                recall_result = await self.rag_client.recall(
                    query=time_query,
                    kb_id=self._raw_kb_id,
                    top_k=self._summary_recall_top_k,
                    threshold=0.3,  # 降低向量检索阈值，让rerank发挥作用
                    rerank=True,  # 启用重排序，基于rerank_score进行阈值过滤
                    # 管理员手动总结：绕过白名单强制不走缓存拿最新数据
                    use_cache=False,
                )
                
                logger.info(f"[CatRAG] 纯文本检索原始响应: {recall_result}")
                
                # 空值检查
                if recall_result is None:
                    logger.warning("[CatRAG] 纯文本检索返回 None")
                    recall_result = {}
                elif not isinstance(recall_result, dict):
                    logger.warning(f"[CatRAG] 纯文本检索返回非字典类型: {type(recall_result)}")
                    recall_result = {}
                
                results = recall_result.get("results") or []
                logger.info(f"[CatRAG] 纯文本检索召回 {len(results)} 条结果")
            
            # 调试：打印每条结果的文本和分数
            for i, r in enumerate(results[:5]):  # 只打印前5条
                if r:
                    text = r.get("text", "")[:100]
                    # 启用rerank时使用 rerank_score，否则使用 vector_score
                    if self._enable_rerank and "rerank_score" in r:
                        score = r.get("rerank_score", 0)
                    else:
                        score = r.get("vector_score", 0)
                    tags = r.get("tags", [])
                    logger.info(f"[CatRAG] 结果 #{i+1}: score={score:.3f}, tags={tags}, text={text}")
            
            # 接受所有召回结果，不再进行额外筛选
            for r in results:
                if r is None:
                    continue
                text = r.get("text", "").strip() if r else ""
                # 启用rerank时使用 rerank_score，否则使用 vector_score
                if self._enable_rerank and "rerank_score" in r:
                    score = r.get("rerank_score", 0)
                else:
                    score = r.get("vector_score", 0)
                tags = r.get("tags", []) if r else []
                
                if text:
                    messages_to_summarize.append(text)
                    logger.info(f"[CatRAG] 检索匹配 (score={score:.3f}, tags={tags}): {text[:100]}")
            
            if messages_to_summarize:
                logger.info(f"[CatRAG] 从原始文件库检索到 {len(messages_to_summarize)} 条消息用于总结（时间：{time_query}）")
                # 输出检索到的内容用于调试
                for i, msg in enumerate(messages_to_summarize, 1):
                    logger.info(f"[CatRAG] 检索内容 #{i}: {msg[:200]}...")
            else:
                yield event.plain_result(f"原始文件库暂无 {time_query} 的消息，无法总结 qwq")
                return

            # 4. 组装待总结文本
            raw_text = "\n".join(messages_to_summarize)

            # 5. 调用 LLM 生成总结（使用配置的提示词）
            umo = event.unified_msg_origin
            provider_id = await self.context.get_current_chat_provider_id(umo=umo)
            
            # 检查 provider_id 是否为空
            if not provider_id:
                logger.error("[CatRAG] 无法获取当前聊天模型 Provider ID")
                yield event.plain_result("LLM 生成总结失败：未找到当前聊天模型 QAQ")
                return
            
            summary_prompt = f"{self._summary_prompt}{raw_text}"
            
            try:
                llm_resp = await self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=summary_prompt
                )
            except Exception as llm_err:
                logger.error(f"[CatRAG] LLM 调用异常: {llm_err}")
                yield event.plain_result(f"LLM 生成总结失败：{llm_err}")
                return
            
            # 空值检查并兼容多种返回格式
            if llm_resp is None:
                logger.error("[CatRAG] LLM 返回 None")
                yield event.plain_result("LLM 生成总结失败：响应为空 QAQ")
                return
            
            # 兼容对象属性和字典访问方式
            if hasattr(llm_resp, 'completion_text'):
                summary_text = llm_resp.completion_text
            elif isinstance(llm_resp, dict):
                summary_text = llm_resp.get("completion_text", "")
            else:
                summary_text = str(llm_resp)
            
            if not summary_text:
                logger.error("[CatRAG] LLM 返回内容为空")
                yield event.plain_result("LLM 生成总结失败：内容为空 QAQ")
                return

            # 6. 总结入库到长记忆保存库
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            await self.rag_client.ingest(
                text=f"[总结 {now}]\n{summary_text}",
                kb_id=self._memory_kb_id,
                source="summary",
                tags=["总结", now, time_query]
            )

            yield event.plain_result(f"已生成 {time_query} 的总结并入库到长记忆保存库喵~\n\n总结内容：\n{summary_text}")

        except Exception as e:
            logger.error(f"[CatRAG] 总结生成失败: {e}")
            yield event.plain_result(f"总结生成失败: {e}")

    @filter.command("rag_summary_now", alias={"rag立即总结"})
    async def rag_summary_now(self, event: AstrMessageEvent):
        """管理员指令：立即总结当前会话累积的消息并入库到长期记忆库
        用法：/rag_summary_now
        无需参数，直接总结 pending_summary 中累积的消息，总结完成后清空队列
        """
        if not self._kb_ready:
            yield event.plain_result("RAG 知识库未就绪 QAQ")
            return

        try:
            session_key, identity_name, _, _, _ = self._get_session_info(event)
            buf = self._message_buffers.get(session_key)
            if not buf or not buf["pending_summary"]:
                yield event.plain_result(f"当前会话暂无待总结的消息 qwq\n（会话：{identity_name}）")
                return

            msg_count = len(buf["pending_summary"])
            logger.info(f"[CatRAG] 手动触发立即总结: 会话={session_key}, 待总结={msg_count} 条")

            # 先 flush 缓冲区，确保原始消息先入库
            await self._flush_buffer(session_key=session_key, reason="立即总结前强制入库")

            # 调用总结逻辑（内部会清空 pending_summary 并入库到长期记忆库）
            summary_text = await self._maybe_summarize_session(session_key)

            if summary_text:
                yield event.plain_result(
                    f"已总结 {msg_count} 条消息并入库到长期记忆保存库喵~\n\n总结内容：\n{summary_text}"
                )
            else:
                yield event.plain_result("总结失败 QAQ，请查看日志")
        except Exception as e:
            logger.error(f"[CatRAG] 立即总结失败: {e}")
            yield event.plain_result(f"立即总结失败: {e}")

    @filter.command("rag_update", alias={"rag更新"})
    async def rag_update(self, event: AstrMessageEvent):
        """管理员指令：检查并更新 RAG 二进制到 GitHub 最新版本
        用法：/rag_update
        更新过程中会保留 config.json、data 目录等用户数据，仅替换二进制和配置文件
        """
        try:
            local_version = self._rag_downloader.get_local_version()
            exe_path = self._rag_downloader._get_executable()
            binary_exists = self._rag_downloader.is_binary_present()

            status_lines = [
                "[CatRAG] RAG 更新检查",
                f"  当前版本: {local_version or '未知'}",
                f"  二进制路径: {exe_path}",
                f"  二进制存在: {'是' if binary_exists else '否'}",
                f"  仓库地址: {self._rag_downloader.repo_url}",
                "",
                "正在检查 GitHub 最新版本..."
            ]
            yield event.plain_result("\n".join(status_lines))

            # 触发检查更新
            updated = await self._rag_downloader.check_and_update()

            if updated:
                new_version = self._rag_downloader.get_local_version()
                yield event.plain_result(
                    f"RAG 已更新到最新版本喵~\n\n"
                    f"  旧版本: {local_version or '未知'}\n"
                    f"  新版本: {new_version}\n"
                    f"  路径: {exe_path}\n\n"
                    f"请使用 /rag_status 确认 RAG 服务状态，如需应用更新请重启 RAG 服务。"
                )
            else:
                latest_info = "（已是最新版本）"
                if not local_version:
                    latest_info = "（未找到本地版本记录）"
                yield event.plain_result(
                    f"RAG 无需更新{latest_info} qwq\n\n"
                    f"  当前版本: {local_version or '未知'}\n"
                    f"  路径: {exe_path}"
                )
        except Exception as e:
            logger.error(f"[CatRAG] 检查更新失败: {e}")
            yield event.plain_result(f"检查更新失败: {e}")

    @filter.command("rag_clear", admin=True)
    async def rag_clear(self, event: AstrMessageEvent):
        """管理员指令：清空原始文件库
        用法：/rag_clear
        """
        if not self._kb_ready:
            yield event.plain_result("RAG 知识库未就绪 QAQ")
            return

        try:
            # 删除并重建原始文件库
            await self.rag_client.kb_delete(self._raw_kb_id)
            await asyncio.sleep(1)  # 等待删除完成
            await self.rag_client.kb_create(
                kb_id=self._raw_kb_id,
                name="原始文件库",
                description="存储原始对话消息，标签含用户名和时间"
            )
            
            yield event.plain_result(f"已清空原始文件库 {self._raw_kb_id} 喵~")
            logger.info(f"[CatRAG] 已清空原始文件库: {self._raw_kb_id}")

        except Exception as e:
            logger.error(f"[CatRAG] 清空知识库失败: {e}")
            yield event.plain_result(f"清空失败: {e}")

    @filter.command("rag_test_add", admin=True)
    async def rag_test_add(self, event: AstrMessageEvent):
        """管理员指令：添加测试消息（用于调试）
        用法：/rag_test_add 2026-06-13 烧年糕 今天天气真好
        """
        if not self._kb_ready:
            yield event.plain_result("RAG 知识库未就绪 QAQ")
            return

        args = event.message_str.split(" ", 3)
        if len(args) < 4:
            yield event.plain_result("用法: /rag_test_add <日期> <用户名> <消息内容>\n示例: /rag_test_add 2026-06-13 烧年糕 今天天气真好")
            return

        date_str = args[1]
        user_name = args[2]
        message_text = args[3]
        
        # 生成标签
        tag = f"chat_{date_str}_test_webchat"
        year_month = date_str[:7]
        tags = [tag, f"chat_{year_month}", "原始", "测试数据"]
        
        # 组装文本（格式：【时间】用户名：消息）
        text = f"【{date_str} 12:00】{user_name}：{message_text}"
        
        try:
            await self.rag_client.ingest(
                text=text,
                kb_id=self._raw_kb_id,
                source="test",
                tags=tags
            )
            yield event.plain_result(f"已添加测试消息到原始文件库喵~\n标签: {tags}\n内容: {text}")
            logger.info(f"[CatRAG] 已添加测试消息: {text}")
        except Exception as e:
            logger.error(f"[CatRAG] 添加测试消息失败: {e}")
            yield event.plain_result(f"添加失败: {e}")

    @filter.command("rag_project", admin=True)
    async def rag_project(self, event: AstrMessageEvent):
        """管理员指令：将指定内容结构化后入库到项目库
        用法：/rag_project <项目名> <项目描述/内容>
        """
        if not self._kb_ready:
            yield event.plain_result("RAG 知识库未就绪 QAQ")
            return

        args = event.message_str.split(" ", 2)
        if len(args) < 3:
            yield event.plain_result("用法: /rag_project <项目名> <项目描述/内容>")
            return

        project_name = args[1]
        project_content = args[2]

        try:
            # 调用 LLM 结构化项目信息
            umo = event.unified_msg_origin
            provider_id = await self.context.get_current_chat_provider_id(umo=umo)
            
            # 检查 provider_id 是否为空
            if not provider_id:
                logger.error("[CatRAG] 无法获取当前聊天模型 Provider ID")
                yield event.plain_result("LLM 结构化项目信息失败：未找到当前聊天模型 QAQ")
                return
            
            struct_prompt = (
                f"如果用户创建了项目「{project_name}」，将项目每一个模块列举出来，"
                f"包括功能、用处、实现的方式逻辑，尽量精简，便于快速查找，单条入库。\n\n"
                f"项目内容：\n{project_content}"
            )
            
            try:
                llm_resp = await self.context.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=struct_prompt
                )
            except Exception as llm_err:
                logger.error(f"[CatRAG] LLM 调用异常: {llm_err}")
                yield event.plain_result(f"LLM 结构化项目信息失败：{llm_err}")
                return
            
            # 空值检查并兼容多种返回格式
            if llm_resp is None:
                logger.error("[CatRAG] LLM 返回 None")
                yield event.plain_result("LLM 结构化项目信息失败：响应为空 QAQ")
                return
            
            # 兼容对象属性和字典访问方式
            if hasattr(llm_resp, 'completion_text'):
                structured_text = llm_resp.completion_text
            elif isinstance(llm_resp, dict):
                structured_text = llm_resp.get("completion_text", "")
            else:
                structured_text = str(llm_resp)
            
            if not structured_text:
                yield event.plain_result("LLM 结构化项目信息失败：内容为空 QAQ")
                return

            # 入库到项目库
            await self.rag_client.ingest(
                text=structured_text,
                kb_id=self._project_kb_id,
                source="project",
                tags=[project_name]
            )

            yield event.plain_result(f"项目「{project_name}」已结构化入库喵~")

        except Exception as e:
            logger.error(f"[CatRAG] 项目入库失败: {e}")
            yield event.plain_result(f"项目入库失败: {e}")

    @filter.command("rag_search")
    async def rag_search(self, event: AstrMessageEvent):
        """手动检索 RAG 知识库
        用法：/rag_search <查询内容>
        """
        if not self._kb_ready:
            yield event.plain_result("RAG 知识库未就绪 QAQ")
            return

        args = event.message_str.split(" ", 1)
        if len(args) < 2:
            yield event.plain_result("用法: /rag_search <查询内容>")
            return

        query = args[1]
        try:
            # 使用所有知识库（包括用户自定义的）
            results = await self.rag_client.recall_all_kbs(
                query=query, kb_ids=self._all_kb_ids,
                top_k=self._recall_top_k,
                threshold=self._recall_threshold
            )

            if not results:
                yield event.plain_result("未检索到相关内容 qwq")
                return

            lines = [f"[RAG 检索结果] 查询: {query}\n"]
            for i, r in enumerate(results, 1):
                if r is None:
                    continue
                kb = r.get("kb_id", "") if r else ""
                # 启用rerank时使用 rerank_score，否则使用 vector_score
                if self._enable_rerank and "rerank_score" in r:
                    score = r.get("rerank_score", 0)
                else:
                    score = r.get("vector_score", 0)
                rerank_score = r.get("rerank_score", 0) if r else 0
                vector_score = r.get("vector_score", 0) if r else 0
                tags = r.get("tags", []) if r else []
                text = r.get("text", "")[:200] if r else ""
                lines.append(f"{i}. [{kb}] (相关度:{score:.2f}, vector:{vector_score:.3f}, rerank:{rerank_score:.1f})")
                lines.append(f"   标签: {tags}")
                lines.append(f"   内容: {text}")

            yield event.plain_result("\n".join(lines))

        except Exception as e:
            yield event.plain_result(f"检索失败: {e}")

    @filter.command("rag_kb_list", alias={"rag知识库列表"})
    async def rag_kb_list(self, event: AstrMessageEvent):
        """列出所有可用的知识库"""
        if not self.rag_client:
            yield event.plain_result("RAG 服务未连接 QAQ")
            return

        try:
            all_kbs = await self.rag_client.kb_list()
            
            lines = ["[可用知识库列表]\n"]
            for kb in all_kbs:
                kb_id = kb.get("id", "")
                kb_name = kb.get("name", "")
                kb_desc = kb.get("description", "")
                is_in_scope = "✓" if kb_id in self._all_kb_ids else " "
                
                lines.append(f"{is_in_scope} {kb_id}")
                lines.append(f"  名称: {kb_name}")
                if kb_desc:
                    lines.append(f"  描述: {kb_desc}")
                lines.append("")
            
            lines.append(f"当前检索范围: {', '.join(self._all_kb_ids)}")
            
            yield event.plain_result("\n".join(lines))
            
        except Exception as e:
            yield event.plain_result(f"获取知识库列表失败: {e}")

    @filter.command("rag_help", alias={"rag帮助"})
    async def rag_help(self, event: AstrMessageEvent):
        """显示 RAG 插件帮助"""
        help_text = (
            "[喵~_rag 知识库插件帮助]\n"
            "  /rag_status      - 查看 RAG 状态\n"
            "  /rag_search      - 手动检索知识库\n"
            "  /rag_kb_list     - 列出所有知识库\n"
            "  /rag_summary     - 生成消息总结并入库（管理员）\n"
            "  /rag_summary_now - 立即总结当前会话累积消息入库长期记忆库（管理员）\n"
            "  /rag_project     - 项目信息入库（管理员）\n"
            "  /rag_update      - 检查并更新 RAG 二进制（管理员）\n"
            "  /rag_clear       - 清空原始文件库（管理员）\n"
            "  /rag_skill       - 查看已加载的插件 Skill\n"
            "  /rag_reload_skill - 重新加载插件 Skill（管理员）\n"
            "  /rag_help        - 显示本帮助\n\n"
            "自动功能：\n"
            "  - 消息按群ID/用户ID隔离攒批入库到原始文件库\n"
            "    （攒够指定条数/字数或超过24小时后批量入库）\n"
            "  - 累积消息达到总结阈值后自动调用 LLM 总结入库到长期记忆库\n"
            "  - LLM 请求时自动检索（向量交集 + 关键词检索 FTS 去重）注入上下文\n"
            "    注入方式：extra_user_content_parts.append(TextPart.mark_as_temp())（临时不入库）\n"
            "  - 替代原生知识库：移除 astr_kb_search，注册本项目 3 个工具 + system_prompt 引导语\n"
            "  - 三级权限体系（0=任何人可读 / 1=许可用户 / 3=管理员）\n"
            "  - 支持用户自定义知识库（配置 extra_kb_ids 或 auto_discover_kb）\n"
            "  - 插件 Skill 注入：加载 skill.md 注入到 system_prompt，\n"
            "    指导 LLM 在聊天/项目场景下主动调用 RAG 工具（可开关）\n\n"
            "Agent 工具（LLM 自主调用，替代原生 astr_kb_search）：\n"
            "  - arecall_to_ragFragment - [首选]跨所有库召回片段\n"
            "  - get_ragRepository     - 获取库列表/单库检索\n"
            "  - rag_warehousing       - 入库到指定库"
        )
        yield event.plain_result(help_text)

    @filter.command("rag_skill", alias={"rag查看skill", "rag查看Skill"})
    async def rag_skill(self, event: AstrMessageEvent):
        """查看当前已加载的插件 Skill 信息

        用法：/rag_skill
        展示 Skill 的元数据（name/description/allowed-tools/version）以及正文长度
        加 `[详细]` 参数可查看完整正文
        """
        if not self._skill_body and not self._skill_metadata:
            yield event.plain_result(
                "当前未加载任何 Skill 喵~ QAQ\n"
                f"请确认插件目录下存在 Skill 文件：{os.path.join(PLUGIN_DIR, self._skill_file)}"
            )
            return

        meta = self._skill_metadata or {}
        name = meta.get("name", "?")
        display_name = meta.get("display_name", "")
        version = meta.get("version", "?")
        author = meta.get("author", "?")
        desc = meta.get("description", "")
        allowed = meta.get("allowed-tools", []) or []

        lines = [
            "[喵~_rag 插件 Skill 状态]",
            f"  名称: {name}" + (f" ({display_name})" if display_name else ""),
            f"  版本: {version}",
            f"  作者: {author}",
            f"  允许工具: {allowed}",
            f"  描述: {desc}",
            f"  正文长度: {len(self._skill_body)} 字符",
            f"  注入开关: {'开启' if self._enable_skill_injection else '关闭'}",
            f"  文件路径: {os.path.join(PLUGIN_DIR, self._skill_file)}",
        ]

        # 详细模式：追加正文预览
        args = event.message_str.split()
        if len(args) > 1 and args[1] in ("详细", "detail", "-v"):
            preview = self._skill_body
            if len(preview) > 1500:
                preview = preview[:1500] + "\n...（已截断，完整内容请直接查看文件）"
            lines.append(f"\n===== Skill 正文预览 =====\n{preview}")

        yield event.plain_result("\n".join(lines))

    @filter.command("rag_reload_skill", admin=True, alias={"rag重载skill", "rag重载Skill"})
    async def rag_reload_skill(self, event: AstrMessageEvent):
        """管理员指令：重新加载插件 Skill 文件

        用法：/rag_reload_skill
        无需重启插件，立即重新读取 skill.md（位置由配置 skill_file 决定），
        下次 LLM 请求即生效。可在编辑 skill.md 后使用此命令热重载。
        """
        try:
            # 记录重载前的状态
            old_name = self._skill_metadata.get("name", "?") if self._skill_metadata else "(空)"
            old_len = len(self._skill_body) if self._skill_body else 0

            # 重新加载
            self._load_skill()

            new_name = self._skill_metadata.get("name", "?") if self._skill_metadata else "(空)"
            new_len = len(self._skill_body) if self._skill_body else 0
            allowed = self._skill_metadata.get("allowed-tools", []) or []

            status = "成功" if self._skill_body else "失败（文件为空或解析失败）"
            yield event.plain_result(
                f"Skill 重载{status}喵~\n\n"
                f"  旧: {old_name} ({old_len} 字符)\n"
                f"  新: {new_name} ({new_len} 字符)\n"
                f"  允许工具: {allowed}\n"
                f"  文件: {os.path.join(PLUGIN_DIR, self._skill_file)}\n\n"
                f"下次 LLM 请求即生效，无需重启插件。"
            )
            logger.info(
                f"[CatRAG] Skill 重载{status}: {old_name}({old_len}) -> {new_name}({new_len})"
            )
        except Exception as e:
            logger.error(f"[CatRAG] 重载 Skill 失败: {e}")
            yield event.plain_result(f"重载 Skill 失败: {e}")

    # ─── 生命周期 ──────────────────────────────────────────────────────────

    async def terminate(self):
        """插件卸载时清理资源"""
        if self.rag_client:
            await self.rag_client.disconnect()
        if self.rag_proc:
            self.rag_proc.stop()
        logger.info("[CatRAG] 插件已卸载")