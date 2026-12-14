TT_METAL_HOME := $(abspath ../../repos/tt-metal)
BUILD_DIR     := $(TT_METAL_HOME)/build_Release
CXX           := /usr/bin/clang++-17

DEFINES := -DBOOST_CONTAINER_NO_LIB -DBOOST_CONTAINER_STATIC_LINK -DFMT_HEADER_ONLY=1
CPM_INCLUDES := $(addprefix -I,$(wildcard $(TT_METAL_HOME)/.cpmcache/*/*/include))

INCLUDES := \
	-I$(TT_METAL_HOME)/ttnn \
	-I$(TT_METAL_HOME)/ttnn/cpp \
	-I$(TT_METAL_HOME)/ttnn/cpp/ttnn/deprecated \
	-I$(TT_METAL_HOME)/ttnn/cpp/ttnn/experimental/tt_lib \
	-I$(TT_METAL_HOME)/tt_metal \
	-I$(TT_METAL_HOME)/tt_metal/api \
	-I$(TT_METAL_HOME)/tt_metal/include \
	-I$(TT_METAL_HOME)/tt_metal/hostdevcommon/api \
	-I$(TT_METAL_HOME)/tt_metal/third_party/umd/device/api \
	$(CPM_INCLUDES) \
	-isystem $(TT_METAL_HOME)/tt_metal/third_party/tracy/public \
	-isystem $(TT_METAL_HOME)/.cpmcache/reflect/e75434c4c5f669e4a74e4d84e0a30d7249c1e66f

CXXFLAGS := -stdlib=libc++ -std=c++20 -O3 -mavx2 -fPIC \
	-Wno-deprecated-declarations -Wno-c99-designator -Wno-shift-op-parentheses \
	$(DEFINES) $(INCLUDES)

LDFLAGS := -stdlib=libc++ -lc++ -lc++abi \
	-Wl,-rpath,$(BUILD_DIR)/lib \
	-Wl,-rpath,$(BUILD_DIR)/ttnn \
	-Wl,-rpath,$(BUILD_DIR)/tt_metal \
	-Wl,-rpath,$(BUILD_DIR)/tt_metal/third_party/umd/device \
	$(BUILD_DIR)/lib/_ttnn.so \
	$(BUILD_DIR)/lib/libtt_metal.so \
	$(BUILD_DIR)/lib/libdevice.so \
	-ldl -lpthread -latomic

all: exp09_asymmetric_pipelines

exp09_asymmetric_pipelines: exp09_asymmetric_pipelines.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f exp09_asymmetric_pipelines *.o
