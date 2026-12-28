"""Output packaging: upload to S3/R2 when configured, else a self-contained
data URI. Keeps large videos off the RunPod response path when object
storage credentials are present in the worker environment."""

import base64
import os
import uuid


def package_output(video_bytes: bytes) -> str:
    bucket = os.environ.get("I2V_S3_BUCKET")
    if bucket and os.environ.get("AWS_ACCESS_KEY_ID"):
        return _upload(video_bytes, bucket)
    return "data:video/mp4;base64," + base64.b64encode(video_bytes).decode("ascii")


def _upload(video_bytes: bytes, bucket: str) -> str:
    import boto3

    key = f"videos/{uuid.uuid4().hex}.mp4"
    client = boto3.client(
        "s3",
        endpoint_url=os.environ.get("I2V_S3_ENDPOINT") or None,  # R2 account endpoint
        region_name=os.environ.get("I2V_S3_REGION", "auto"),
    )
    client.put_object(Bucket=bucket, Key=key, Body=video_bytes, ContentType="video/mp4")
    public_base = os.environ.get("I2V_PUBLIC_BASE_URL")
    return f"{public_base.rstrip('/')}/{key}" if public_base else f"s3://{bucket}/{key}"
