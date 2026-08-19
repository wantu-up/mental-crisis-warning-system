"""
LLM API 调用模块
==================
封装大语言模型 API 调用,支持 DeepSeek 和通义千问

原有功能:
- call_llm(): 调用 LLM 生成回复
- 兼容 DeepSeek API (OpenAI 兼容格式)
"""

import json
import logging
from typing import Optional, Dict, List
from openai import OpenAI

from config import settings

logger = logging.getLogger(__name__)


def call_llm(
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.7,
    max_tokens: int = 1000,
    model: str = None,
) -> str:
    """
    调用 LLM 生成回复

    使用 DeepSeek API (OpenAI 兼容格式)
    如果 DeepSeek 不可用,自动降级到通义千问

    Args:
        prompt: 用户提示词
        system_prompt: 系统提示词(可选)
        temperature: 温度参数(0-1),越高越随机
        max_tokens: 最大生成token数
        model: 模型名(可选,默认用配置文件中的)

    Returns:
        LLM 生成的文本回复

    Raises:
        Exception: API 调用失败
    """
    model_name = model or settings.LLM_MODEL

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        client = OpenAI(
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
        )

        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        result = response.choices[0].message.content.strip()
        logger.debug(f"LLM调用成功: model={model_name}, tokens={response.usage.total_tokens}")
        return result

    except Exception as e:
        logger.error(f"DeepSeek API调用失败: {e}")

        # 降级到通义千问
        if settings.QWEN_API_KEY:
            logger.info("降级到通义千问...")
            try:
                client = OpenAI(
                    api_key=settings.QWEN_API_KEY,
                    base_url=settings.QWEN_BASE_URL,
                )
                response = client.chat.completions.create(
                    model=settings.QWEN_MODEL,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                result = response.choices[0].message.content.strip()
                logger.debug(f"通义千问调用成功")
                return result
            except Exception as e2:
                logger.error(f"通义千问也调用失败: {e2}")

        raise Exception(f"所有LLM API调用失败: {e}")


def call_llm_json(
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.1,
    max_tokens: int = 500,
) -> dict:
    """
    调用 LLM 并解析 JSON 响应

    Args:
        prompt: 用户提示词
        system_prompt: 系统提示词
        temperature: 温度(建议低温保证格式)
        max_tokens: 最大token数

    Returns:
        解析后的 dict

    Raises:
        json.JSONDecodeError: JSON 解析失败
        Exception: API 调用失败
    """
    result = call_llm(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # 处理可能被 ```json 包裹的情况
    content = result.strip()
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()

    return json.loads(content)


def call_llm_stream(
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.7,
    max_tokens: int = 1000,
):
    """
    流式调用 LLM

    Args:
        prompt: 用户提示词
        system_prompt: 系统提示词
        temperature: 温度
        max_tokens: 最大token数

    Yields:
        每个 token 的文本片段
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    client = OpenAI(
        api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
    )

    stream = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )

    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            yield chunk.choices[0].delta.content


if __name__ == "__main__":
    # 测试 LLM 调用
    try:
        result = call_llm("你好,请简单介绍一下自己。")
        print(f"LLM 回复: {result}")
    except Exception as e:
        print(f"LLM 调用失败: {e}")
        print("请检查 .env 文件中的 LLM_API_KEY 和 LLM_BASE_URL 配置")
