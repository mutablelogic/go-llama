# syntax=docker/dockerfile:1
#
# gollama on docker-cudaml's images: built on ml-dev and run on ml-rt, at the
# tag of the submodule, so it links the libraries it was tested with. ggml's
# backends are picked at runtime: CUDA, else Vulkan, else the best CPU variant.
#
#   ML_TAG  the base images' tag: <version>-<arch>, <version>-jetson-arm64, or latest

ARG ML_REGISTRY=ghcr.io/mutablelogic
ARG ML_TAG=latest

###############################################################################
# Build

FROM ${ML_REGISTRY}/ml-dev:${ML_TAG} AS build
ARG GO_VERSION
ARG TARGETARCH
ARG VERSION=dev
ADD https://go.dev/dl/go${GO_VERSION}.linux-${TARGETARCH}.tar.gz /tmp/go.tar.gz
RUN tar -C /usr/local -xzf /tmp/go.tar.gz && rm /tmp/go.tar.gz
ENV PATH=/usr/local/go/bin:${PATH} GOTOOLCHAIN=local GOWORK=off
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN go build -ldflags "-s -w -X github.com/mutablelogic/go-server/pkg/version.GitTag=${VERSION}" \
      -o /out/gollama ./cmd/gollama

###############################################################################
# Runtime

FROM ${ML_REGISTRY}/ml-rt:${ML_TAG}
COPY --from=build /out/gollama /usr/local/bin/gollama
# Models and voices in /var/lib/gollama, task files in /var/cache/gollama
ENV GOLLAMA_ADDR=:8084 \
    XDG_DATA_HOME=/var/lib \
    XDG_CACHE_HOME=/var/cache
EXPOSE 8084
ENTRYPOINT ["gollama"]
CMD ["run"]
