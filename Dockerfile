# syntax=docker/dockerfile:1
FROM python:3.12-slim-bookworm

ARG TARGETARCH
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && case "$TARGETARCH" in \
        amd64) arch=x86_64; sha=f651a7f478affbc386d2b1a64b8583893b7d81760fb00de7b1ce75a7f8c244ec ;; \
        arm64) arch=aarch64; sha=8992da970524571f6d41973b66f0f868098db78078e9268118e2d903608a905f ;; \
        *) echo "Unsupported Obscura architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac \
    && curl -fsSL "https://github.com/h4ckf0r0day/obscura/releases/download/v0.2.8/obscura-${arch}-linux.tar.gz" -o /tmp/obscura.tar.gz \
    && echo "$sha  /tmp/obscura.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/obscura.tar.gz -C /usr/local/bin \
    && rm /tmp/obscura.tar.gz \
    && obscura --version

WORKDIR /workspace
CMD ["sleep", "infinity"]
