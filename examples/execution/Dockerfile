# Build once; benchmark execution uses --pull=never and has no network.
FROM python:3.10-slim-bookworm
RUN pip install --no-cache-dir \
    openpyxl==3.1.5 pandas==2.2.3 numpy==1.26.4 pyext==0.7
# The runner supplies a numeric, non-root UID and clears image environment.
WORKDIR /tmp
