from minio_util import MinioClient
import os

# Initialize Minio client
client = MinioClient()

# Specify the bucket name
bucket_name = "prc-2025-datasets"

# List files in the bucket
bucket_files = client.list_files(bucket_name)

# Directory to download files to
local_directory = "./data"

client.download_missing(bucket_name, local_directory, prefix="")
