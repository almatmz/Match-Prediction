FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml requirements.lock.txt ./
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.lock.txt

RUN python -c "from tls_requests.models.libraries import TLSLibrary; TLSLibrary.load()" > /tmp/tls-library-build.log 2>&1 || (tail -30 /tmp/tls-library-build.log && exit 1)
COPY src ./src
RUN pip install --no-deps --no-build-isolation .
COPY migrations ./migrations
COPY tests ./tests
COPY scripts ./scripts
RUN useradd --uid 10001 --create-home pitchpulse && mkdir data artifacts && chown -R pitchpulse:pitchpulse /app
USER pitchpulse
EXPOSE 8000
CMD ["python", "-m", "src.cli", "serve"]
