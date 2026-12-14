TT_METAL_HOME := $(abspath ../../repos/tt-metal)
BUILD_DIR     := $(TT_METAL_HOME)/build_Release
CXX           := /usr/bin/clang++-17

DEFINES := -DBOOST_CONTAINER_NO_LIB -DBOOST_CONTAINER_STATIC_LINK -DFMT_HEADER_ONLY=1

INCLUDES := \
	-I$(TT_METAL_HOME)/ttnn \
	-I$(TT_METAL_HOME)/ttnn/cpp \
	-I$(TT_METAL_HOME)/ttnn/cpp/ttnn/deprecated \
	-I$(TT_METAL_HOME)/ttnn/cpp/ttnn/experimental/tt_lib \
	-I$(TT_METAL_HOME)/tt_metal/api \
	-I$(TT_METAL_HOME)/tt_metal/hostdevcommon/api \
	-I$(TT_METAL_HOME)/tt_metal/third_party/umd/device/api \
	-I$(TT_METAL_HOME)/.cpmcache/flatbuffers/2c4062bffa52fa4157b1b4deeae73395df475fda/include \
	-I$(TT_METAL_HOME)/.cpmcache/magic_enum/4d76fe0a5b27a0e62d6c15976d02b33c54207096/include \
	-I$(TT_METAL_HOME)/.cpmcache/fmt/73b5ec45edbd92babfd91c3777a9e1ab9cac8238/include \
	-I$(TT_METAL_HOME)/.cpmcache/json/798e0374658476027d9723eeb67a262d0f3c8308/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_core/e679bef5c160cf29d0f37d549881dc5f5a58c332/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_assert/3ab1f6f9db9a884ad9a641164dbb6589a5aa7e2d/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_config/0bad5ba3b48288a243894aa801ed6eccbef70b60/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_static_assert/4be2778cf9cc81907a60618aede8cc2794ead5e2/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_throw_exception/af21673c57a398b5939be5615af8d2614136f98b/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_container/5fb02b14b46d0d84e7a0ce09e2ea5e963d5d93bd/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_intrusive/4a7bf962355d8580809cea3c68f55bbaaa746e64/include \
	-I$(TT_METAL_HOME)/.cpmcache/boost_move/c59effd88face3140123440bc5425ee60328f08d/include \
	-I$(TT_METAL_HOME)/.cpmcache/xtensor/4a957e26c765b48cbec4a4235fe9e518d5a85d3d/include \
	-I$(TT_METAL_HOME)/.cpmcache/xtl/0918808959d33a292c551b9f014a0e808bc4a95c/include \
	-I$(TT_METAL_HOME)/.cpmcache/xtensor-blas/190c3a4314355b67291a7d78b20a2100de3f8f54/include \
	-isystem $(TT_METAL_HOME)/tt_metal/third_party/tracy/public \
	-isystem $(TT_METAL_HOME)/.cpmcache/reflect/e75434c4c5f669e4a74e4d84e0a30d7249c1e66f

CXXFLAGS := -stdlib=libc++ -std=c++20 -O3 -mavx2 -fPIC -Wno-deprecated-declarations -Wno-c99-designator -Wno-shift-op-parentheses $(DEFINES) $(INCLUDES)

LDFLAGS := -stdlib=libc++ -lc++ -lc++abi \
	-Wl,-rpath,$(BUILD_DIR)/lib \
	-Wl,-rpath,$(BUILD_DIR)/ttnn \
	-Wl,-rpath,$(BUILD_DIR)/tt_metal \
	-Wl,-rpath,$(BUILD_DIR)/tt_metal/third_party/umd/device \
	$(BUILD_DIR)/lib/_ttnn.so \
	$(BUILD_DIR)/lib/libtt_metal.so \
	$(BUILD_DIR)/lib/libdevice.so \
	-ldl -lpthread -latomic -lncursesw

.PHONY: all clean probe

all: grayskull-metal-chat

grayskull-metal-chat: grayskull_metal_chat.cpp grayskull_engine.hpp gguf_bpe.hpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

probe_device: probe_device.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f probe_device grayskull-metal-chat *.o
