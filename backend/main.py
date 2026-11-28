import asyncio
import os
from contextlib import asynccontextmanager

from env import ENABLE_MCP, ENABLE_RAG, OLLAMA_TEXT_MODEL
from utils.load_config import load_config

# Load all global configs
load_config()

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from utils.models import generate_with_ollama_stream
from utils.promptsArchive import (get_general_image_prompt,
                                  get_general_text_prompt)
from utils.user_memory import UserMemoryManager
from utils.utils import (generate_sse_data,
                         should_use_mcp_plugin)
if ENABLE_MCP:
    from mcp_plugins.mcp_stream import get_mcp_client
    from mcp_plugins.postgres_mcp import run_postgres_mcp_tool

if ENABLE_RAG:
    from rag.rag import run_rag_analyzing, retrieveRAGResult

@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not ENABLE_MCP:
        yield
        return

    client = get_mcp_client()
    # 异步上下文管理客户端连接
    async with client:
        # 初始化连接
        await client.ping()
        yield


# Initialize FastAPI app
app = FastAPI(lifespan=lifespan)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Force GPU usage
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Initialize memory manager
user_memory_manager = UserMemoryManager()

# 日志工具函数
async def log_to_management(level: str, message: str, **kwargs):
    """异步发送日志到管理后台，不阻塞主流程"""
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            await client.post(
                "http://localhost:8200/api/v1/log",
                json={
                    "level": level,
                    "module": "ollama_service",
                    "message": message,
                    **kwargs,
                },
            )
    except Exception:
        # 日志发送失败不影响主业务，静默处理
        pass


def log_async(level: str, message: str, **kwargs):
    """非阻塞日志记录"""
    asyncio.create_task(log_to_management(level, message, **kwargs))


def generate_qwenvl_prompt(query: str, memory, rag_result: list[str] = []):
    history = memory.load_memory_variables({}).get("history", "")

    # 构造文本内容
    prompt_text = get_general_image_prompt(query, history)

    # 返回标准 message 列表（用于模型调用）
    return prompt_text


@app.get("/clean_context/{chat_id}")
async def clean_context(chat_id: str):
    user_memory_manager.clean_memory(chat_id, OLLAMA_TEXT_MODEL)
    user_memory_manager.clean_memory(chat_id, "qwen2.5vl:7b")
    return

@app.post("/analyze")
async def analyze(request: Request):
    data = await request.json()
    try:
        user_prompt = data.get("prompt", "")
        images = data.get("images", [])
        chat_id = data.get("chat_id", "default")

        # Async generator function
        async def generate_stream():
            # print("into generate stream------------------------------")
            full_response = ""
            # Select model based on input
            # Keep the qwen instance temporarily
            # llm = qwen_model if images else qwen3_model
            llm = OLLAMA_TEXT_MODEL
            memory = user_memory_manager.get_memory(chat_id, llm)

            rag_result = []
            filtered_rag_result = []
            classification = "unknown"
            retrieval = "not_attempted"

            # 有图片时跳过 RAG，直接使用多模态模型 qwen2.5vl
            if ENABLE_RAG and not images:
                try:
                    async for chunk in run_rag_analyzing(
                        text=user_prompt,
                        images=images,
                    ):
                        yield generate_sse_data(chunk)
                        if chunk == "loading: rag_searching \n\n":
                            classification = "agricultural"
                            retrieval = "failed"
                            rag_result = await retrieveRAGResult(text=user_prompt)
                            retrieval = "success" if rag_result else "empty"
                        elif chunk == "loading: rag_no_relation \n\n":
                            classification = "general"

                    rag_imgs = []
                    print("rag res: -----------", rag_result)
                    if len(rag_result) > 0:
                        for res in rag_result:
                            print("rag result----------------", res)
                            if res.get("image"):
                                rag_imgs.append(res)
                    filtered_rag_result = [res for res in rag_result if not res.get("image")]
                    if rag_imgs and filtered_rag_result:
                        yield generate_sse_data("**从知识库检索到下列相关图片:** \n\n")
                        for img in rag_imgs:
                            yield generate_sse_data(f"RAG image: {img['image']}, title: {img['title']} \n\n")

                    print("filtered rag res: ---------", filtered_rag_result)

                except Exception as error:
                    rag_result = []
                    filtered_rag_result = []
                    retrieval = "failed" if classification == "agricultural" else "not_attempted"
                    log_async(
                        "WARNING", "RAG unavailable; using deterministic fallback",
                        chat_id=chat_id, error_code="RAG_UNAVAILABLE",
                        error_type=type(error).__name__,
                    )
                    yield generate_sse_data("loading: rag_unavailable \n\n")

            if ENABLE_RAG and not images and (
                classification == "unknown"
                or (classification == "agricultural" and (
                    retrieval == "failed" or (retrieval == "success" and not filtered_rag_result)
                ))
            ):
                # Operational notices are not factual model answers: leave memory untouched.
                if classification == "unknown":
                    notice = (
                        "I couldn't determine whether this question needs the agricultural "
                        "knowledge base. Please rephrase or try again.\n\n"
                        "无法确定此问题是否需要农业知识库，请换一种说法或稍后重试。"
                    )
                else:
                    notice = (
                        "I couldn't retrieve usable agricultural references, so I can't "
                        "provide a grounded answer. Please try again later.\n\n"
                        "未能检索到可用的农业参考资料，暂时无法提供有依据的回答，请稍后重试。"
                    )
                yield generate_sse_data(notice)
                yield 'data: {"type": "done"}\n\n'
                return

            try:
                prompt = user_prompt
                # Create the prompt based on model
                if images:
                    prompt = generate_qwenvl_prompt(user_prompt, memory, filtered_rag_result)
                else:
                    postgres_mcp_context: list[str] = []
                    if ENABLE_MCP and should_use_mcp_plugin(user_prompt):
                        print("should use mcp----------")
                        async for item in run_postgres_mcp_tool(
                            user_prompt, postgres_mcp_context, filtered_rag_result
                        ):
                            full_response += item
                            yield generate_sse_data(item)
                        memory.save_context(
                            {"input": user_prompt}, {"response": full_response}
                        )
                        yield 'data: {"type": "done"}\n\n'
                        return
                    prompt = get_general_text_prompt(
                        query=user_prompt,
                        history=memory.load_memory_variables({}).get("history", []),
                        rag_result=filtered_rag_result,
                    )
                if ENABLE_RAG and not images and classification == "agricultural" and retrieval == "empty":
                    notice = (
                        "No matching references were found in the knowledge base. The following "
                        "is general guidance, not a verified knowledge-base answer.\n\n"
                        "知识库中未找到匹配的参考资料。以下仅为一般性建议，并非经知识库验证的回答。\n\n"
                    )
                    full_response += notice
                    yield generate_sse_data(notice)
                    prompt += (
                        "\n\nThe knowledge-base search succeeded but returned no matching references. "
                        "Provide cautious general guidance only, not a verified knowledge-base answer. "
                        "Do not invent citations or claim any sources were retrieved, including from "
                        "earlier conversation. Avoid confident diagnoses and specific pesticide "
                        "application instructions (products, doses, timing, or mixing). Explain "
                        "uncertainty and ask for relevant details or recommend local expert advice."
                    )
                print("prompt------------------", prompt)
                inside_think = False
                async for chunk in generate_with_ollama_stream(
                    model="qwen2.5vl:7b" if images else OLLAMA_TEXT_MODEL,
                    prompt=prompt,
                    image=images,
                ):
                    done = (
                        bool(chunk.get("done"))
                        if isinstance(chunk, dict) and "done" in chunk
                        else False
                    )
                    if done:
                        memory.save_context(
                            {"input": user_prompt}, {"response": full_response}
                        )
                        yield 'data: {"type": "done"}\n\n'
                        return
                    token = (
                        str(chunk.get("response"))
                        if isinstance(chunk, dict) and "response" in chunk
                        else str(chunk)
                    )
                    idx = -1
                    if not inside_think:
                        idx = token.find("<think>")
                        if idx != -1:
                            inside_think = True
                    else:
                        idx = token.find("</think>")
                        if idx != -1:
                            inside_think = False
                    if idx == -1 and not inside_think:
                        print("token-------------", token)
                        full_response += token
                        yield generate_sse_data(token)

            except Exception as e:
                # 🆕 记录错误日志到管理后台
                log_async(
                    "ERROR",
                    f"Ollama API调用失败: {str(e)}",
                    model_name=llm,
                    chat_id=chat_id,
                    error_code="OLLAMA_API_ERROR",
                )
                yield generate_sse_data(f"generate_stream error: {str(e)}", "error")

        # Return streaming response
        return StreamingResponse(
            generate_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as e:
        log_async(
            "ERROR",
            f"分析接口异常: {str(e)}",
            chat_id=data.get("chat_id", "unknown"),
            error_code="ANALYZE_API_ERROR",
        )
        pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
