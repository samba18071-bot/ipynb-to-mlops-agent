import importlib
from pathlib import Path, PurePosixPath
from typing import Protocol

from pydantic import SecretStr


def _safe_key(key: str) -> str:
    if not key or "\x00" in key or "\\" in key:
        raise ValueError(f"Unsafe object storage key: {key!r}")
    p = PurePosixPath(key)
    if p.is_absolute() or any(part in {"..", ""} for part in p.parts):
        raise ValueError(f"Unsafe object storage key: {key!r}")
    return p.as_posix()


class ObjectStore(Protocol):
    """Protocol for durable artifact storage (local disk, Azure Blob, or S3-compatible)."""

    @property
    def backend_name(self) -> str:
        ...

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        ...

    def get_bytes(self, key: str) -> bytes | None:
        ...

    def exists(self, key: str) -> bool:
        ...

    def delete(self, key: str) -> None:
        ...


class LocalObjectStore:
    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def backend_name(self) -> str:
        return "local"

    def _path(self, key: str) -> Path:
        clean = _safe_key(key)
        candidate = (self._root / clean).resolve()
        if self._root not in candidate.parents:
            raise ValueError(f"Unsafe object storage key: {key!r}")
        return candidate

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def get_bytes(self, key: str) -> bytes | None:
        target = self._path(key)
        if not target.is_file():
            return None
        return target.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> None:
        target = self._path(key)
        if target.exists():
            target.unlink()


class AzureBlobObjectStore:
    """Durable object store backed by Azure Blob Storage."""

    def __init__(self, connection_string: SecretStr | str, container_name: str = "mlops-artifacts") -> None:
        conn = (
            connection_string.get_secret_value()
            if isinstance(connection_string, SecretStr)
            else connection_string
        )
        blob_mod = importlib.import_module("azure.storage.blob")
        self._service = blob_mod.BlobServiceClient.from_connection_string(conn.strip())
        self._container = self._service.get_container_client(container_name)
        self._content_settings_cls = blob_mod.ContentSettings
        try:
            if not self._container.exists():
                self._container.create_container()
        except Exception:
            # Container may already exist or race during concurrent cold starts
            pass

    @property
    def backend_name(self) -> str:
        return "azure"

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        clean = _safe_key(key)
        self._container.upload_blob(
            name=clean,
            data=data,
            overwrite=True,
            content_settings=self._content_settings_cls(content_type=content_type),
        )

    def get_bytes(self, key: str) -> bytes | None:
        clean = _safe_key(key)
        blob = self._container.get_blob_client(clean)
        try:
            return blob.download_blob().readall()
        except Exception:
            return None

    def exists(self, key: str) -> bool:
        clean = _safe_key(key)
        return bool(self._container.get_blob_client(clean).exists())

    def delete(self, key: str) -> None:
        clean = _safe_key(key)
        try:
            self._container.delete_blob(clean)
        except Exception:
            pass


class S3ObjectStore:
    """Durable object store backed by AWS S3 or any S3-compatible service (MinIO, R2)."""

    def __init__(
        self,
        bucket: str,
        region: str = "us-east-1",
        endpoint_url: str | None = None,
    ) -> None:
        boto3 = importlib.import_module("boto3")
        kwargs = {"region_name": region}
        if endpoint_url:
            kwargs["endpoint_url"] = endpoint_url
        self._bucket = bucket
        self._client = boto3.client("s3", **kwargs)

    @property
    def backend_name(self) -> str:
        return "s3"

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        clean = _safe_key(key)
        self._client.put_object(
            Bucket=self._bucket,
            Key=clean,
            Body=data,
            ContentType=content_type,
        )

    def get_bytes(self, key: str) -> bytes | None:
        clean = _safe_key(key)
        try:
            resp = self._client.get_object(Bucket=self._bucket, Key=clean)
            return resp["Body"].read()
        except Exception:
            return None

    def exists(self, key: str) -> bool:
        clean = _safe_key(key)
        try:
            self._client.head_object(Bucket=self._bucket, Key=clean)
            return True
        except Exception:
            return False

    def delete(self, key: str) -> None:
        clean = _safe_key(key)
        try:
            self._client.delete_object(Bucket=self._bucket, Key=clean)
        except Exception:
            pass


def build_object_store(
    backend: str,
    workspaces_dir: Path,
    azure_connection_string: SecretStr | None = None,
    azure_container: str = "mlops-artifacts",
    s3_bucket: str | None = None,
    s3_region: str = "us-east-1",
    s3_endpoint_url: str | None = None,
) -> ObjectStore:
    mode = (backend or "local").strip().lower()
    if mode == "azure" and azure_connection_string is not None:
        val = azure_connection_string.get_secret_value().strip()
        if val:
            return AzureBlobObjectStore(azure_connection_string, azure_container)
    if mode == "s3" and s3_bucket:
        return S3ObjectStore(s3_bucket, region=s3_region, endpoint_url=s3_endpoint_url)
    return LocalObjectStore(workspaces_dir / "_objects")
