#!/bin/bash
# Download, verify and unpack the Crosson FFT clear-mask tar from the CryoCloud scratch bucket.
#
# The bucket is not public, so a link has to be signed.  Run this on the hub, where the
# credentials live; to pull from elsewhere (heimdal has no SSH route back to the hub), run
# step 1 on the hub and paste the URL it prints into step 2 on the other machine.
#
# Signed links last at most an hour, because the hub's own credentials are one-hour role
# sessions.  The scratch bucket itself is cleared after a few days, so if the object has gone,
# rebuild it with ~/crosson_fft_export (see the notes in crosson_fft_cloud_request.md).
set -euo pipefail

OBJECT=s3://nasa-cryo-scratch/smithb/crosson_fft_export/crosson_fft_clear_2019_2025.tar
SHA256=589008bf085ae07777211bd40cbedc2b8a2a9b1dd3505794bb7e446f87953367

# 1. sign a link (on the hub)
URL=$(aws s3 presign "$OBJECT" --expires-in 3600)

# 2. fetch, check and unpack (anywhere, within the hour)
curl -fL -o crosson_fft_clear_2019_2025.tar "$URL"
echo "$SHA256  crosson_fft_clear_2019_2025.tar" | sha256sum -c -
tar xf crosson_fft_clear_2019_2025.tar
echo "unpacked into $PWD/crosson_fft_clear_2019_2025/"
