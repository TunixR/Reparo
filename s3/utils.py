import asyncio
import threading
import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import aioboto3
from botocore.config import Config

from settings import (
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    S3_BUCKET,
    S3_MAX_CONCURRENT_DOWNLOADS,
    S3_POOL_CONNECTIONS,
    S3_URL,
)


@dataclass
class _LimitedClient:
    """An S3 client, and the semaphore that caps the downloads all its calls run at once."""

    s3: Any  # aioboto3 ships no type stubs for its clients.
    downloads: asyncio.Semaphore = field(
        default_factory=lambda: asyncio.Semaphore(S3_MAX_CONCURRENT_DOWNLOADS)
    )


@dataclass
class _SharedClient:
    """The client the app opened, and the event loop its connections belong to."""

    loop: asyncio.AbstractEventLoop
    client: _LimitedClient
    exit_stack: AsyncExitStack


@dataclass
class _Clients:
    shared: _SharedClient | None = None


_clients = _Clients()
# A session per thread: sessions aren't thread-safe, and the sync endpoints' S3 calls
# (`orm_events.py`) run on threadpool threads.
_sessions = threading.local()


def _new_client() -> Any:  # aioboto3 ships no type stubs for its clients.
    """A client context of this thread's session, which loads the S3 model once."""
    session: aioboto3.Session | None = getattr(_sessions, "session", None)
    if session is None:
        session = _sessions.session = aioboto3.Session()
    return session.client(
        "s3",
        endpoint_url=S3_URL,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name="us-east-1",
        config=Config(max_pool_connections=S3_POOL_CONNECTIONS),
    )


class S3Client:
    @staticmethod
    async def open() -> None:
        """Open the client every call on this event loop reuses, until `close`.

        The app opens it in its lifespan. Its connections belong to the loop that
        opened it, so calls on another loop (`populate.py`, `asyncio.run`, tests)
        open a client of their own for the call.
        """
        if _clients.shared is not None:
            return
        exit_stack = AsyncExitStack()
        client = await exit_stack.enter_async_context(_new_client())
        _clients.shared = _SharedClient(
            loop=asyncio.get_running_loop(),
            client=_LimitedClient(client),
            exit_stack=exit_stack,
        )

    @staticmethod
    async def close() -> None:
        """Close the client `open` opened, if any."""
        shared, _clients.shared = _clients.shared, None
        if shared is not None:
            await shared.exit_stack.aclose()

    @staticmethod
    @asynccontextmanager
    async def _client() -> AsyncIterator[_LimitedClient]:
        """The open client on its own loop, so its downloads share one limit;
        elsewhere a client, and a limit, of the call's own."""
        shared = _clients.shared
        if shared is not None and shared.loop is asyncio.get_running_loop():
            yield shared.client
            return
        async with _new_client() as client:
            yield _LimitedClient(client)

    @staticmethod
    async def upload_bytes(
        file_bytes: bytes, content_type: str, bucket: str = S3_BUCKET
    ) -> str:
        """
        Uploads bytes to the specified S3 bucket and returns the S3 URI.

        Args:
            file_bytes (bytes): The bytes to upload.
            content_type (str): The content type of the file.
            bucket (str): The S3 bucket to upload to. Defaults to S3_BUCKET.
        Returns:
            str: The S3 key of the uploaded file.
        """
        key = str(uuid.uuid4())
        async with S3Client._client() as client:
            await client.s3.put_object(
                Bucket=bucket, Key=key, Body=file_bytes, ContentType=content_type
            )
        return key

    @staticmethod
    async def download_bytes(key: str, bucket: str = S3_BUCKET) -> bytes:
        """
        Downloads bytes from the specified S3 bucket using the given key.

        Args:
            key (str): The S3 key of the file to download.
            bucket (str): The S3 bucket to download from. Defaults to S3_BUCKET.
        Returns:
            bytes: The downloaded file bytes.
        """
        async with S3Client._client() as client:
            return await _get_object_bytes(client, bucket, key)

    @staticmethod
    async def bulk_download_bytes(
        keys: list[str], bucket: str = S3_BUCKET
    ) -> dict[str, bytes]:
        """
        Downloads multiple files from the specified S3 bucket using the given keys.
        The app's downloads share `S3_MAX_CONCURRENT_DOWNLOADS` at a time.

        Args:
            keys (list[str]): The S3 keys of the files to download.
            bucket (str): The S3 bucket to download from. Defaults to S3_BUCKET.
        Returns:
            dict[str, bytes]: A dictionary mapping S3 keys to their downloaded file bytes,
                in the order of `keys`.
        Raises:
            The error of the first key, in the order of `keys`, whose download failed.
        """
        unique_keys = list(dict.fromkeys(keys))
        if not unique_keys:
            return {}
        async with S3Client._client() as client:
            # Every download finishes before the client can close, failed or not.
            results = await asyncio.gather(
                *(_get_object_bytes(client, bucket, key) for key in unique_keys),
                return_exceptions=True,
            )
        downloaded: dict[str, bytes] = {}
        for key, result in zip(unique_keys, results, strict=True):
            if isinstance(result, BaseException):
                raise result
            downloaded[key] = result
        return downloaded

    @staticmethod
    async def delete_object(key: str, bucket: str = S3_BUCKET) -> None:
        """
        Deletes an object from the specified S3 bucket using the given key.

        Args:
            key (str): The S3 key of the file to delete.
            bucket (str): The S3 bucket to delete from. Defaults to S3_BUCKET.
        """
        async with S3Client._client() as client:
            await client.s3.delete_object(Bucket=bucket, Key=key)

    @staticmethod
    async def bulk_delete_objects(keys: list[str], bucket: str = S3_BUCKET) -> None:
        """
        Deletes multiple objects from the specified S3 bucket using the given keys.

        Args:
            keys (list[str]): The S3 keys of the files to delete.
            bucket (str): The S3 bucket to delete from. Defaults to S3_BUCKET.
        """
        objects = [{"Key": key} for key in keys]
        async with S3Client._client() as client:
            await client.s3.delete_objects(Bucket=bucket, Delete={"Objects": objects})


async def _get_object_bytes(client: _LimitedClient, bucket: str, key: str) -> bytes:
    async with client.downloads:
        obj = await client.s3.get_object(Bucket=bucket, Key=key)
        return await obj["Body"].read()
