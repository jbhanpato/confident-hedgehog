import os
from minio import Minio
from minio.error import S3Error
from dotenv import load_dotenv
import re
from tqdm import tqdm

load_dotenv()


class MinioClient:
    def __init__(
        self,
        endpoint: str = os.getenv("MINIO_ENDPOINT") or "localhost:9000",
        access_key: str = os.getenv("MINIO_ACCESS_KEY") or "access_key",
        secret_key: str = os.getenv("MINIO_SECRET_KEY") or "secret_key",
        secure: bool = bool(os.getenv("MINIO_SECURE", "True")),
        verbose: bool = True,
    ) -> None:
        self.client = Minio(
            endpoint, access_key=access_key, secret_key=secret_key, secure=secure
        )
        self.verbose = verbose

    def list_files(self, bucket_name: str, prefix: str = "") -> list:
        """
        List all files in a bucket. Optional: provide prefix to filter.
        """
        try:
            objects = self.client.list_objects(
                bucket_name, prefix=prefix, recursive=True
            )
            filenames = [obj.object_name for obj in objects]
            return filenames
        except S3Error as e:
            print(f"Error listing objects: {e}")
            return []

    def extract_current_version(self, filenames) -> int | None:
        """
        Given a list of filenames like:
        ['confident-hedgehog_v1.parquet', 'confident-hedgehog_v1.parquet_result.json']
        Return the highest version number as an integer.
        """
        versions = []

        for name in filenames:
            match = re.search(r"_v(\d+)", name)
            if match:
                versions.append(int(match.group(1)))

        if not versions:
            return None  # or raise an error
        return max(versions)

    def upload_file(self, bucket_name: str, file_path: str, object_name: str) -> None:
        """
        Upload a file to the specified bucket with the given object name.

        Parameters
        ----------
        bucket_name : str
            The name of the bucket to upload the file to.
        file_path : str
            The local path of the file to upload.
        object_name : str
            The name to assign to the object in the bucket.
        """
        try:
            self.client.fput_object(bucket_name, object_name, file_path)
            print(f"{file_path} uploaded as {object_name}") if self.verbose else None
        except S3Error as e:
            print(f"Error uploading object: {e}")

    def download_file(self, bucket_name: str, file_path: str, object_name: str) -> None:
        """
        Download a file from the specified bucket.

        Parameters
        ----------
        bucket_name : str
            The name of the bucket to download the file from.
        file_path : str
            The local path where the downloaded file should be saved.
        object_name : str
            The name of the object in the bucket to download.
        """
        try:
            self.client.fget_object(bucket_name, object_name, file_path)
            print(f"{object_name} downloaded to {file_path}") if self.verbose else None
        except S3Error as e:
            print(f"Error downloading object: {e}")

    def download_missing(
        self, bucket_name: str, local_dir: str, prefix: str = ""
    ) -> None:
        """
        Download files from a MinIO bucket that do not exist locally.

        Parameters
        ----------
        bucket_name : str
            Name of the bucket
        local_dir : str
            Local directory to store downloaded files
        prefix : str
            Optional prefix to filter object names, defaults to ""
        """
        # Ensure the destination directory exists
        os.makedirs(local_dir, exist_ok=True)

        try:
            # objects = self.client.list_objects(bucket_name, prefix=prefix, recursive=True)
            objects = self.list_files(bucket_name, prefix)

            for obj in tqdm(objects):
                # print(f"Downwloading {obj} to {local_dir}") if self.verbose else None

                local_path = os.path.join(local_dir, obj)

                # If file already exists locally, skip it
                if os.path.exists(local_path):
                    continue

                # Ensure subdirectories exist (if object contains folders)
                os.makedirs(os.path.dirname(local_path), exist_ok=True)

                # Download the file
                # self.client.fget_object(bucket_name, obj.object_name, local_path)
                # print(f"Downloaded: {obj.object_name}")
                self.download_file(bucket_name, local_path, obj)

        except S3Error as e:
            print(f"Error downloading objects: {e}")


class Submission:
    def __init__(
        self,
        bucket_name: str,
        client: MinioClient,
        team_name: str = "confident-hedgehog",
    ) -> None:
        self.team_name = team_name
        self.bucket_name = bucket_name
        self.client = client

    @property
    def version(self):
        files = self.client.list_files(self.bucket_name, prefix="")
        version = self.client.extract_current_version(files)
        if version is None:
            return 0
        else:
            return version

    def submit(self, filepath: str, final: bool = False):
        if self.version is not None:
            submission_version = self.version + 1
        else:
            submission_version = 0

        if final:
            object_name = f"{self.team_name}_final.parquet"
        else:
            object_name = f"{self.team_name}_v{submission_version}.parquet"

        try:
            print(f"Uploading {object_name}")
            self.client.upload_file(
                bucket_name=self.bucket_name,
                file_path=filepath,
                object_name=object_name,
            )
            print("Success")
        except Exception as e:
            print(e)

        return


if __name__ == "__main__":
    opensky = MinioClient()
    bucket_name = "prc-2025-confident-hedgehog"

    print(f"Bucket: {bucket_name}")

    files = opensky.list_files(bucket_name=bucket_name, prefix="")
    print(f"Files in bucket: {files}")

    version = opensky.extract_current_version(filenames=files)
    print(f"Current version = {version}")

    submission = Submission(
        bucket_name=bucket_name, team_name="confident-hedgehog", client=opensky
    )

    # Submit to bucket, incrementing version number.
    #   submission.submit(filepath="data/fuel_rank_submission.parquet", final=False)    # Submit for ranking
    #   submission.submit(filepath="data/fuel_rank_submission.parquet", final=True)     # Submit as final version
