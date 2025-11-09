import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union, AsyncGenerator
from openai import AsyncOpenAI, AsyncAzureOpenAI
from config import (
    API_KEY,
    LLM_MODEL,
    LLM_MAX_TOKENS,
    LLM_TEMPERATURE,
    BASE_URL,
    AZURE_API_VERSION,
    LLM_PROVIDER,
)
# from logging_config import get_logger

logger = logging.getLogger("llm_client")


class MessageContent:
    """Base class for message content."""

    pass


class TextContent(MessageContent):
    """Text content for messages."""

    def __init__(self, text: str):
        self.text = text

    def to_dict(self) -> Dict[str, str]:
        return {"type": "text", "text": self.text}


class ImageContent(MessageContent):
    """Image content for messages."""

    def __init__(self, image_url: str, image_type: str = "data:image/png;base64"):
        self.image_url = image_url
        self.image_type = image_type

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "image_url",
            "image_url": {"url": f"{self.image_type},{self.image_url}"},
        }


class Message:
    """Represents a chat message with support for multimodal content."""

    def __init__(self, role: str, content: Union[str, List[MessageContent]]):
        self.role = role
        if isinstance(content, str):
            self.content = [TextContent(content)]
        else:
            self.content = content

    def to_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "content": [item.to_dict() for item in self.content]}

    @classmethod
    def text_message(cls, role: str, text: str) -> "Message":
        """Create a text-only message."""
        return cls(role, text)

    @classmethod
    def image_message(
        cls,
        role: str,
        text: str,
        image_url: str,
        image_type: str = "data:image/png;base64",
    ) -> "Message":
        """Create a message with both text and image."""
        content = [ImageContent(image_url, image_type), TextContent(text)]
        return cls(role, content)


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def create_chat_completion(
        self, messages: List[Message], max_tokens: int, temperature: float, model: str
    ) -> str:
        """Create a chat completion and return the response content."""
        pass

    @abstractmethod
    async def create_chat_completion_stream(
        self, messages: List[Message], max_tokens: int, temperature: float, model: str
    ) -> AsyncGenerator[str, None]:
        """Create a streaming chat completion and yield response chunks."""
        pass


class AzureOpenAIProvider(LLMProvider):
    """Azure OpenAI provider implementation."""

    def __init__(self, api_key: str, base_url: str, api_version: str):
        self.client = AsyncAzureOpenAI(
            azure_endpoint=base_url, api_key=api_key, api_version=api_version
        )
        # logger.info(f"Azure OpenAI client initialized with base URL: {base_url}")

    async def create_chat_completion(
        self, messages: List[Message], max_tokens: int, temperature: float, model: str
    ) -> str:
        """Create a chat completion using Azure OpenAI."""
        # logger.info(f"🔗 Azure OpenAI chat completion - model: {model}, max_tokens: {max_tokens}, temperature: {temperature}")
        # logger.debug(f"📝 Messages count: {len(messages)}")

        try:
            # logger.info("📞 Making API call to Azure OpenAI")
            response = await self.client.chat.completions.create(
                model=model,
                messages=[msg.to_dict() for msg in messages],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            # logger.info("✅ Azure OpenAI API call successful")
            result = response.choices[0].message.content.strip()
            # logger.info(f"📏 Response length: {len(result)}")
            return result
        except Exception as e:
            # logger.error(f"❌ Azure OpenAI API error: {e}", exc_info=True)
            # logger.error(f"🔍 Error type: {type(e).__name__}")
            raise

    async def create_chat_completion_stream(
        self, messages: List[Message], max_tokens: int, temperature: float, model: str
    ) -> AsyncGenerator[str, None]:
        """Create a streaming chat completion using Azure OpenAI."""
        # logger.info(f"🔄 Azure OpenAI streaming chat completion - model: {model}, max_tokens: {max_tokens}, temperature: {temperature}")
        # logger.info(f"📝 Messages count: {len(messages)}")

        try:
            # logger.info("📞 Making streaming API call to Azure OpenAI")
            stream = await self.client.chat.completions.create(
                model=model,
                messages=[msg.to_dict() for msg in messages],
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
            # logger.info("✅ Azure OpenAI streaming API call successful")

            chunk_count = 0
            total_content_length = 0
            empty_chunks = 0
            # logger.info("📡 Starting to receive streaming chunks from Azure OpenAI...")

            async for chunk in stream:
                chunk_count += 1
                # logger.info(f"📦 Azure OpenAI raw chunk #{chunk_count} received")

                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    content_length = len(content)
                    total_content_length += content_length

                    # logger.info(f"📤 Azure OpenAI content chunk #{chunk_count}: length={content_length}, content='{content[:30]}{'...' if len(content) > 30 else ''}'")
                    # logger.info(f"📊 Cumulative content length: {total_content_length}")
                    yield content
                else:
                    empty_chunks += 1
                    # logger.info(f"📭 Azure OpenAI empty chunk #{chunk_count} (no content)")

            # Comprehensive streaming summary
            summary_message = (
                f"🎉 Azure OpenAI streaming completed - Total raw chunks: {chunk_count}"
            )
            summary_message += f" | Content chunks: {chunk_count - empty_chunks}"
            summary_message += f" | Empty chunks: {empty_chunks}"
            summary_message += f" | Total content length: {total_content_length}"
            summary_message += (
                f" | Average chunk size: {total_content_length / (chunk_count - empty_chunks):.1f}"
                if (chunk_count - empty_chunks) > 0
                else " | Average chunk size: N/A"
            )
            summary_message += f" | Content efficiency: {(chunk_count - empty_chunks) / chunk_count * 100:.1f}%"
            # logger.info(summary_message)

        except Exception as e:
            # logger.error(f"❌ Azure OpenAI streaming API error: {e}", exc_info=True)
            # logger.error(f"🔍 Error type: {type(e).__name__}")
            raise


class OpenAIProvider(LLMProvider):
    """Regular OpenAI provider implementation."""

    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)
        # logger.info("OpenAI client initialized")

    async def create_chat_completion(
        self, messages: List[Message], max_tokens: int, temperature: float, model: str
    ) -> str:
        """Create a chat completion using regular OpenAI."""
        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[msg.to_dict() for msg in messages],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            # logger.error(f"OpenAI API error: {e}", exc_info=True)
            raise

    async def create_chat_completion_stream(
        self, messages: List[Message], max_tokens: int, temperature: float, model: str
    ) -> AsyncGenerator[str, None]:
        """Create a streaming chat completion using regular OpenAI."""
        # logger.info(f"🔄 OpenAI streaming chat completion - model: {model}, max_tokens: {max_tokens}, temperature: {temperature}")
        # logger.info(f"📝 Messages count: {len(messages)}")

        try:
            # logger.info("📞 Making streaming API call to OpenAI")
            stream = await self.client.chat.completions.create(
                model=model,
                messages=[msg.to_dict() for msg in messages],
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
            )
            # logger.info("✅ OpenAI streaming API call successful")

            chunk_count = 0
            total_content_length = 0
            empty_chunks = 0
            # logger.info("📡 Starting to receive streaming chunks from OpenAI...")

            async for chunk in stream:
                chunk_count += 1
                # logger.info(f"📦 OpenAI raw chunk #{chunk_count} received")

                if chunk.choices[0].delta.content is not None:
                    content = chunk.choices[0].delta.content
                    content_length = len(content)
                    total_content_length += content_length

                    # logger.info(f"📤 OpenAI content chunk #{chunk_count}: length={content_length}, content='{content[:30]}{'...' if len(content) > 30 else ''}'")
                    # logger.info(f"📊 Cumulative content length: {total_content_length}")
                    yield content
                else:
                    empty_chunks += 1
                    # logger.info(f"📭 OpenAI empty chunk #{chunk_count} (no content)")

            # Comprehensive streaming summary
            summary_message = (
                f"🎉 OpenAI streaming completed - Total raw chunks: {chunk_count}"
            )
            summary_message += f" | Content chunks: {chunk_count - empty_chunks}"
            summary_message += f" | Empty chunks: {empty_chunks}"
            summary_message += f" | Total content length: {total_content_length}"
            summary_message += (
                f" | Average chunk size: {total_content_length / (chunk_count - empty_chunks):.1f}"
                if (chunk_count - empty_chunks) > 0
                else " | Average chunk size: N/A"
            )
            summary_message += f" | Content efficiency: {(chunk_count - empty_chunks) / chunk_count * 100:.1f}%"
            # logger.info(summary_message)

        except Exception as e:
            # logger.error(f"❌ OpenAI streaming API error: {e}", exc_info=True)
            # logger.error(f"🔍 Error type: {type(e).__name__}")
            raise


class LLMClient:
    """Unified LLM client that wraps different providers."""

    def __init__(self):
        self.provider = self._create_provider()
        # logger.info(f"LLM client initialized with provider: {type(self.provider).__name__}")

    def _create_provider(self) -> LLMProvider:
        """Create the appropriate provider based on configuration."""
        if not API_KEY:
            raise ValueError("API_KEY is required but not found in configuration")

        if LLM_PROVIDER == "azure":
            return AzureOpenAIProvider(
                api_key=API_KEY, base_url=BASE_URL, api_version=AZURE_API_VERSION
            )
        elif LLM_PROVIDER == "openai":
            return OpenAIProvider(api_key=API_KEY)
        else:
            raise ValueError(
                f"Unknown provider '{LLM_PROVIDER}'. Supported providers: 'azure', 'openai'"
            )

    async def chat_completion(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
    ) -> str:
        """Create a chat completion using the configured provider."""
        # Use defaults if not provided
        max_tokens = max_tokens or LLM_MAX_TOKENS
        temperature = temperature or LLM_TEMPERATURE
        model = model or LLM_MODEL

        return await self.provider.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            model=model,
        )

    async def chat_completion_stream(
        self,
        messages: List[Message],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Create a streaming chat completion using the configured provider."""
        # Use defaults if not provided
        max_tokens = max_tokens or LLM_MAX_TOKENS
        temperature = temperature or LLM_TEMPERATURE
        model = model or LLM_MODEL

        async for chunk in self.provider.create_chat_completion_stream(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            model=model,
        ):
            yield chunk

    async def simple_chat(self, user_input: str, system_prompt: str) -> str:
        """Simple chat interface with user input and system prompt."""
        # logger.info(f"🤖 Starting simple_chat with input length: {len(user_input)}")
        # logger.debug(f"📝 System prompt: {system_prompt[:100]}...")

        messages = [
            Message.text_message("system", system_prompt),
            Message.text_message("user", user_input),
        ]

        try:
            # logger.info("📞 Calling LLM provider for chat completion")
            response = await self.chat_completion(messages)
            # logger.info(f"✅ Received response, length: {len(response)}")
            return response
        except Exception as e:
            # logger.error(f"❌ Error in simple_chat: {e}", exc_info=True)
            raise

    async def simple_chat_stream(
        self, user_input: str, system_prompt: str
    ) -> AsyncGenerator[str, None]:
        """Simple streaming chat interface with user input and system prompt."""
        # logger.info(f"🔄 Starting simple_chat_stream with input length: {len(user_input)}")
        # logger.debug(f"📝 System prompt: {system_prompt[:100]}...")

        messages = [
            Message.text_message("system", system_prompt),
            Message.text_message("user", user_input),
        ]

        try:
            # logger.info("📞 Calling LLM provider for streaming chat completion")
            chunk_count = 0
            async for chunk in self.chat_completion_stream(messages):
                chunk_count += 1
                # logger.debug(f"📦 Received chunk #{chunk_count}: {chunk[:50]}...")
                yield chunk
            # logger.info(f"✅ Streaming completed, total chunks: {chunk_count}")
        except Exception as e:
            # logger.error(f"❌ Error in simple_chat_stream: {e}", exc_info=True)
            raise

    async def image_chat(
        self,
        user_text: str,
        image_url: str,
        system_prompt: str,
        image_type: str = "data:image/png;base64",
    ) -> str:
        """Convenience method for chat with image input."""
        messages = [
            Message.text_message("system", system_prompt),
            Message.image_message("user", user_text, image_url, image_type),
        ]
        return await self.chat_completion(messages)

    def is_available(self) -> bool:
        """Check if the LLM client has real AI capabilities."""
        return True
