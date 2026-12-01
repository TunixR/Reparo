from typing import Any, override

from s3.utils import S3Client, S3DeleteError
from settings import S3_BUCKET

_STORE: dict[str, Any] = {}


def clear_store() -> None:
    _STORE.clear()


class MockS3Client(S3Client):
    @staticmethod
    @override
    async def upload_bytes(
        file_bytes: bytes, content_type: str, bucket: str = S3_BUCKET
    ) -> str:
        key = str(len(_STORE) + 1)
        _STORE[key] = {
            "bytes": file_bytes,
            "content_type": content_type,
            "bucket": bucket,
        }
        return key

    @staticmethod
    @override
    async def download_bytes(key: str, bucket: str = S3_BUCKET) -> bytes:
        if key in _STORE and _STORE[key]["bucket"] == bucket:
            return _STORE[key]["bytes"]
        raise KeyError(f"Key {key} not found in bucket {bucket}.")

    @staticmethod
    @override
    async def delete_object(key: str, bucket: str = S3_BUCKET) -> None:
        if key in _STORE and _STORE[key]["bucket"] == bucket:
            del _STORE[key]
        else:
            raise KeyError(f"Key {key} not found in bucket {bucket}.")

    @staticmethod
    @override
    async def bulk_download_bytes(
        keys: list[str], bucket: str = S3_BUCKET
    ) -> dict[str, bytes]:
        result: dict[str, bytes] = {}
        for key in keys:
            if key in _STORE and _STORE[key]["bucket"] == bucket:
                result[key] = _STORE[key]["bytes"]
            else:
                raise KeyError(f"Key {key} not found in bucket {bucket}.")
        return result

    @staticmethod
    @override
    async def bulk_delete_objects(keys: list[str], bucket: str = S3_BUCKET) -> None:
        kept = [key for key in keys if _STORE.get(key, {}).get("bucket") != bucket]
        for key in set(keys) - set(kept):
            del _STORE[key]
        if kept:
            raise S3DeleteError(kept)
