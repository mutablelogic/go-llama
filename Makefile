# Paths to packages
DOCKER=$(shell which docker)
GIT=$(shell which git)
GO=$(shell which go)
CMAKE=$(shell which cmake)

# Set OS and Architecture
ARCH ?= $(shell arch | tr A-Z a-z | sed 's/x86_64/amd64/' | sed 's/i386/amd64/' | sed 's/armv7l/arm/' | sed 's/aarch64/arm64/')
OS ?= $(shell uname | tr A-Z a-z)
VERSION ?= $(shell git describe --tags --always | sed 's/^v//')

# Paths for building. ggml, llama.cpp and whisper.cpp are built by the docker-cudaml
# submodule, at the versions it pins, and installed to PREFIX
BUILD_DIR ?= build
PREFIX ?= $(BUILD_DIR)/install
override PREFIX := $(abspath $(PREFIX))
CUDAML := third_party/docker-cudaml
export PKG_CONFIG_PATH := $(PREFIX)/lib/pkgconfig
LIBS_PC := $(PREFIX)/lib/pkgconfig/llama.pc $(PREFIX)/lib/pkgconfig/whisper.pc
ifeq ($(OS),linux)
export CGO_LDFLAGS := $(CGO_LDFLAGS) -Wl,-rpath,$(PREFIX)/lib
endif

# Default docker file is non-cuda
DOCKER_FILE := etc/Dockerfile.debian
DOCKER_SUFFIX := ""
DOCKER_REGISTRY ?= ghcr.io/mutablelogic
DOCKER_PUSH ?= 0
DOCKER_BUILD_FLAGS :=

# Build flags
BUILD_MODULE := $(shell cat go.mod | head -1 | cut -d ' ' -f 2)
BUILD_LD_FLAGS := -X $(BUILD_MODULE)/pkg/version.GitSource=${BUILD_MODULE}
BUILD_LD_FLAGS += -X $(BUILD_MODULE)/pkg/version.GitTag=$(shell git describe --tags --always)
BUILD_LD_FLAGS += -X $(BUILD_MODULE)/pkg/version.GitBranch=$(shell git name-rev HEAD --name-only --always)
BUILD_LD_FLAGS += -X $(BUILD_MODULE)/pkg/version.GitHash=$(shell git rev-parse HEAD)
BUILD_LD_FLAGS += -X $(BUILD_MODULE)/pkg/version.GoBuildTime=$(shell date -u '+%Y-%m-%dT%H:%M:%SZ')
BUILD_FLAGS = -ldflags "-s -w $(BUILD_LD_FLAGS)" 

# Docker
DOCKER_TAG := ${DOCKER_REGISTRY}/go-llama${DOCKER_SUFFIX}-${OS}-${ARCH}:${VERSION}

ifeq ($(DOCKER_PUSH),1)
	DOCKER_BUILD_FLAGS += --push
endif

#####################################################################
# BUILD

# Make go-llama (includes server run command)
go-llama: $(LIBS_PC)
	@echo "Building go-llama"
	@${GO} build ${BUILD_FLAGS} -o ${BUILD_DIR}/go-llama ./cmd/go-llama

# Make go-llama-client (no server run command)
go-llama-client:
	@echo "Building go-llama-client"
	@${GO} build ${BUILD_FLAGS} -tags client -o ${BUILD_DIR}/go-llama ./cmd/go-llama

#####################################################################
# LIBRARIES

# Build ggml, llama.cpp and whisper.cpp (with parakeet) with docker-cudaml, and install them to PREFIX.
# Backends are detected (CUDA, Vulkan; Metal on macOS) and can be set
# with GGML_CUDA=ON|OFF, GGML_VULKAN=ON|OFF and so on. Build and install
# are separate makes, so -j never installs before the build has finished
libs: submodule
	@$(MAKE) -C $(CUDAML) ggml llama whisper PREFIX=$(PREFIX) BUILD_DIR=$(abspath $(BUILD_DIR))/cudaml
	@$(MAKE) -C $(CUDAML) install PREFIX=$(PREFIX) BUILD_DIR=$(abspath $(BUILD_DIR))/cudaml

# One libs build makes every file in LIBS_PC. They are chained, so make -j
# runs it once: each later file is only built if the first build missed it
$(firstword $(LIBS_PC)):
	@$(MAKE) libs

$(wordlist 2,$(words $(LIBS_PC)),$(LIBS_PC)): $(firstword $(LIBS_PC))
	@test -f $@ || $(MAKE) libs

#####################################################################
# DOCKER

# Build docker container
docker: docker-dep submodule
	@echo build docker image: ${DOCKER_TAG} for ${OS}/${ARCH}
	@${DOCKER} build \
		${DOCKER_BUILD_FLAGS} \
		--tag ${DOCKER_TAG} \
		--build-arg ARCH=${ARCH} \
		--build-arg OS=${OS} \
		--build-arg BUILD_JOBS=${BUILD_JOBS} \
		--build-arg SOURCE=${BUILD_MODULE} \
		--build-arg VERSION=${VERSION} \
		--build-arg GGML_CUDA=${GGML_CUDA} \
		--build-arg GGML_VULKAN=${GGML_VULKAN} \
		-f ${DOCKER_FILE} .

# Push docker container
docker-push: docker-dep 
	@echo push docker image: ${DOCKER_TAG}
	@${DOCKER} push ${DOCKER_TAG}

#####################################################################
# TEST

# Test flags
TEST_FLAGS ?=

# Run all tests
test: test-sys test-pkg

# Test llamacpp bindings
# Note: -p 1 is required because llama.cpp with Metal uses shared GPU state that isn't thread-safe
test-sys: $(LIBS_PC)
	@echo "Running tests (sys)"
	@${GO} test -p 1 ${TEST_FLAGS} ./sys/...

# Test pkg (higher-level APIs)
test-pkg: $(LIBS_PC)
	@echo "Running tests (pkg)"
	@${GO} test ${TEST_FLAGS} ./pkg/llamacpp/...

# Run tests with verbose output
test-v: $(LIBS_PC)
	@echo "Running tests (verbose)"
	@${GO} test -p 1 ${TEST_FLAGS} -v ./sys/llamacpp/...

#####################################################################
# THIRD PARTY DEPENDENCIES

.PHONY: libs test test-sys test-pkg test-v submodule submodule-clean docker-dep cmake-dep git-dep go-dep mkdir clean

# Submodule checkout, at the pinned commits
submodule: git-dep
	@${GIT} submodule update --init --recursive

# Submodule clean (ONLY cleans submodules, not main repo)
submodule-clean: git-dep
	@echo "Cleaning submodules only"
	@${GIT} submodule sync --recursive
	@${GIT} submodule update --init --force --recursive
	@${GIT} submodule foreach --recursive git clean -ffdx	

# Check for docker
docker-dep:
	@test -f "${DOCKER}" && test -x "${DOCKER}"  || (echo "Missing docker binary" && exit 1)

# Check for cmake
cmake-dep:
	@test -f "${CMAKE}" && test -x "${CMAKE}"  || (echo "Missing cmake binary" && exit 1)

# Check for git
git-dep:
	@test -f "${GIT}" && test -x "${GIT}"  || (echo "Missing git binary" && exit 1)

# Check for go
go-dep:
	@test -f "${GO}" && test -x "${GO}"  || (echo "Missing go binary" && exit 1)

#####################################################################
# CLEAN

# Make build directory
mkdir:
	@echo Mkdir ${BUILD_DIR}
	@install -d ${BUILD_DIR}
	@echo Mkdir ${PREFIX}
	@install -d ${PREFIX}

# Clean - only removes build artifacts, does NOT reset git or clean submodules
clean:
	@echo "Cleaning build artifacts"
	@rm -rf ${BUILD_DIR}

# go mod tidy
go-tidy: go-dep
	@echo Tidy
	@${GO} mod tidy
	@${GO} clean -cache
