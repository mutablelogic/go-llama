# Paths to packages
GIT=$(shell which git)
GO=$(shell which go)
CMAKE=$(shell which cmake)

# Set OS
OS ?= $(shell uname | tr A-Z a-z)

# Modules come from go.mod, not a go.work in a parent directory
GOWORK ?= off
export GOWORK

# Paths for building. ggml, llama.cpp and whisper.cpp are built by the docker-cudaml
# submodule, at the versions it pins, and installed to PREFIX. Set PREFIX to
# libraries installed elsewhere, such as /opt/ggml in the ml-dev image, to use them
BUILD_DIR ?= build
PREFIX ?= $(BUILD_DIR)/install
override PREFIX := $(abspath $(PREFIX))
CUDAML := third_party/docker-cudaml
export PKG_CONFIG_PATH := $(PREFIX)/lib/pkgconfig
LIBS_PC := $(addprefix $(PREFIX)/lib/pkgconfig/,llama.pc mtmd.pc llama-common.pc whisper.pc parakeet.pc)
ifeq ($(OS),linux)
export CGO_LDFLAGS := $(CGO_LDFLAGS) -Wl,-rpath,$(PREFIX)/lib
endif

# Test flags, such as -short to skip the tests which download models
TEST_FLAGS ?=

# Version, from the git tag and branch
VERSION_PKG = github.com/mutablelogic/go-server/pkg/version
BUILD_LD_FLAGS += -X $(VERSION_PKG).GitTag=$(shell git describe --tags --always)
BUILD_LD_FLAGS += -X $(VERSION_PKG).GitBranch=$(shell git name-rev HEAD --name-only --always)
BUILD_FLAGS = -ldflags "-s -w ${BUILD_LD_FLAGS}"

#####################################################################
# BUILD

# Build the gollama server into BUILD_DIR
build: go-dep $(LIBS_PC)
	@echo "Build gollama"
	@${GO} build ${BUILD_FLAGS} -o ${BUILD_DIR}/gollama ./cmd/gollama

# Build gollama without the server, with the "client" tag, which needs none
# of the libraries
client: go-dep
	@echo "Build gollama client"
	@CGO_ENABLED=0 ${GO} build -tags client ${BUILD_FLAGS} -o ${BUILD_DIR}/gollama ./cmd/gollama

#####################################################################
# DOCKER

# The gollama image is built on docker-cudaml's ml-dev and runs on its ml-rt,
# at the submodule's tag. PLATFORM is generic (amd64, arm64: CUDA, Vulkan,
# CPU) or jetson (arm64: CUDA on JetPack 6)
DOCKER ?= $(shell which docker)
DOCKER_REGISTRY ?= ghcr.io/mutablelogic
DOCKER_BUILD_FLAGS ?=
ML_REGISTRY ?= ghcr.io/mutablelogic
PLATFORM ?= generic
ARCH ?= $(shell uname -m | sed -e 's/x86_64/amd64/' -e 's/aarch64/arm64/')
VERSION ?= $(patsubst v%,%,$(shell git describe --tags --always))
ML_VERSION = $(patsubst v%,%,$(shell git -C $(CUDAML) describe --tags))
GO_VERSION = $(shell sed -n 's/^go //p' go.mod)
TAG_SUFFIX = $(if $(filter jetson,$(PLATFORM)),jetson-$(ARCH),$(ARCH))
DOCKER_IMAGE = $(DOCKER_REGISTRY)/gollama:$(VERSION)-$(TAG_SUFFIX)

# Build the image, and check gollama runs in it, with its libraries
docker: submodule docker-dep
	@echo "Build $(DOCKER_IMAGE)"
	@$(DOCKER) buildx build --platform linux/$(ARCH) --load $(DOCKER_BUILD_FLAGS) \
	  --build-arg ML_REGISTRY=$(ML_REGISTRY) \
	  --build-arg ML_TAG=$(ML_VERSION)-$(TAG_SUFFIX) \
	  --build-arg GO_VERSION=$(GO_VERSION) \
	  --build-arg VERSION=$(VERSION) \
	  -f docker/Dockerfile -t $(DOCKER_IMAGE) .
	@$(DOCKER) run --rm $(DOCKER_IMAGE) --help > /dev/null

docker-push: docker
	@$(DOCKER) push $(DOCKER_IMAGE)

#####################################################################
# LIBRARIES

# Build ggml, llama.cpp and whisper.cpp (with parakeet) with docker-cudaml, and install them to PREFIX.
# Backends are detected (CUDA, Vulkan; Metal on macOS) and can be set
# with GGML_CUDA=ON|OFF, GGML_VULKAN=ON|OFF and so on. Build and install
# are separate makes, so -j never installs before the build has finished
libs: submodule
	@$(MAKE) -C $(CUDAML) ggml llama whisper PREFIX=$(PREFIX) BUILD_DIR=$(abspath $(BUILD_DIR))/cudaml
	@$(MAKE) -C $(CUDAML) install PREFIX=$(PREFIX) BUILD_DIR=$(abspath $(BUILD_DIR))/cudaml

# One libs build makes every file in LIBS_PC. Each file depends on the one
# before it, so make -j runs one build at a time: a file is only built when
# the builds before it missed it
$(firstword $(LIBS_PC)):
	@$(MAKE) libs

$(foreach n,$(wordlist 2,$(words $(LIBS_PC)),$(shell seq $(words $(LIBS_PC)))),$(eval $(word $(n),$(LIBS_PC)): $(word $(shell expr $(n) - 1),$(LIBS_PC))))

$(wordlist 2,$(words $(LIBS_PC)),$(LIBS_PC)):
	@test -f $@ || $(MAKE) libs

#####################################################################
# TEST

# Vet, then run the tests, from the recipe, so make -j doesn't start them
# before vet succeeds. -p 1, as Metal's shared GPU state isn't safe across
# test processes
test: vet
	@$(MAKE) unit-test

vet: go-dep $(LIBS_PC)
	@echo "Vet"
	@${GO} vet ./...
	@CGO_ENABLED=0 ${GO} vet -tags client ./cmd/... ./cache/cmd/...
	@CGO_ENABLED=0 ${GO} build ./httpclient/...

unit-test: go-dep $(LIBS_PC)
	@echo "Unit tests"
	@${GO} test -p 1 ${TEST_FLAGS} ./...

race-test: go-dep $(LIBS_PC)
	@echo "Race tests"
	@${GO} test -p 1 -race ${TEST_FLAGS} ./...

#####################################################################
# THIRD PARTY DEPENDENCIES

.PHONY: build client docker docker-push docker-dep libs test vet unit-test race-test tidy submodule submodule-clean cmake-dep git-dep go-dep clean

# Submodule checkout, at the pinned commits
submodule: git-dep
	@${GIT} submodule update --init --recursive

# Submodule clean (ONLY cleans submodules, not main repo)
submodule-clean: git-dep
	@echo "Cleaning submodules only"
	@${GIT} submodule sync --recursive
	@${GIT} submodule update --init --force --recursive
	@${GIT} submodule foreach --recursive git clean -ffdx

# Check for cmake
cmake-dep:
	@test -f "${CMAKE}" && test -x "${CMAKE}"  || (echo "Missing cmake binary" && exit 1)

# Check for git
git-dep:
	@test -f "${GIT}" && test -x "${GIT}"  || (echo "Missing git binary" && exit 1)

# Check for docker
docker-dep:
	@test -f "${DOCKER}" && test -x "${DOCKER}"  || (echo "Missing docker binary" && exit 1)

# Check for go
go-dep:
	@test -f "${GO}" && test -x "${GO}"  || (echo "Missing go binary" && exit 1)

#####################################################################
# CLEAN

# Clean - only removes build artifacts, does NOT reset git or clean submodules
clean:
	@echo "Cleaning build artifacts"
	@rm -rf ${BUILD_DIR}

# go mod tidy
tidy: go-dep
	@echo "Tidy"
	@${GO} mod tidy
