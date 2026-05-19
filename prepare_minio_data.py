"""Prepare and upload the 4-market input arrays to MinIO.

For each market in {PSV, PUN, HH, PJM}:
  1. Run preprocessing (LOESS detrending).
  2. Compute innovations eps_t = X_t - (1 - alpha) * X_{t-1}.
  3. Upload eps_t and the terminal value X0 (= X_T) as ``.npy`` arrays under
     ``${MINIO_INPUT_PREFIX}{MARKET}_eps.npy`` / ``_X0.npy``.

Configuration is read from environment variables (see ``config.py``).
"""

import io
import sys

import numpy as np
from minio import Minio

import config
from innovations import ALPHA_TCN, compute_innovations
from preprocessing import MARKETS, preprocess


def upload_npy(client: Minio, arr: np.ndarray, bucket: str, key: str) -> None:
    buf = io.BytesIO()
    np.save(buf, arr)
    buf.seek(0)
    client.put_object(
        bucket, key, buf,
        length=buf.getbuffer().nbytes,
        content_type='application/octet-stream',
    )


def main() -> int:
    client = config.minio_client()
    bucket = config.bucket()
    prefix = config.input_prefix()

    try:
        list(client.list_objects(bucket, prefix=prefix, recursive=True))
    except Exception as e:
        print(f'ERROR: cannot reach MinIO ({e})')
        print(f'  Endpoint: {config.endpoint()}')
        print(f'  Bucket:   {bucket}')
        return 1

    print(f'Uploading 4-market arrays to s3://{bucket}/{prefix}')
    print('=' * 70)

    for key in MARKETS:
        alpha = ALPHA_TCN[key]
        data  = preprocess(key)
        eps   = compute_innovations(data['detrended'], alpha).values
        X0    = float(data['detrended'].iloc[-1])

        eps_key = prefix + f'{key}_eps.npy'
        X0_key  = prefix + f'{key}_X0.npy'

        upload_npy(client, eps, bucket, eps_key)
        upload_npy(client, np.array(X0), bucket, X0_key)

        print(f'  [{key}] alpha={alpha:.4f}  T={len(eps):4d}  '
              f'std={eps.std():.4f}  X0={X0:+.4f}')
        print(f'    -> s3://{bucket}/{eps_key}')
        print(f'    -> s3://{bucket}/{X0_key}')

    print('\nUpload complete.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
