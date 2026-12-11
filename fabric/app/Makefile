# fabric/app/Makefile builds chan_test, the test of the channelizer in the fabric (../channelizer), and its overlay, for a board design with the channelizer (make board in ..).
# It uses PolarFire-Discovery's apps.mk and Apps/common, from the submodule ../PolarFire-Discovery.
#
#   make                 compile chan_test and the overlay chan_window.dtbo (in a container of the build image, see Apps/apps.mk in ../PolarFire-Discovery)
#   make vectors         write build/chan_vectors.bin with the channelizer's model (needs the repository's Python environment)
#   make load            copy the overlay to the board and load it (/dev/uioN named chan-window appears)
#   make unload          unload it
#   make run-test        copy chan_test and the vectors to the board and run them
#   make remote BUILD_HOST=host   compile chan_test and chan_window.dtbo on that host, in a container of its build image, and copy them back:
#                        for a machine that keeps the image elsewhere (make -o chan_test -o chan_window.dtbo run-test then runs them)

PFD    ?= ../PolarFire-Discovery
COMMON := $(abspath $(PFD)/Apps/common)
EXTRA_MOUNTS ?= $(COMMON):/common:ro

include $(PFD)/Apps/apps.mk

CXXFLAGS += -I$(if $(filter docker,$(TOOLCHAIN)),/common,$(COMMON))
PYTHON ?= ../../.venv/bin/python

.DEFAULT_GOAL := all
BUILD_HOST ?=
REMOTE_DIR ?= /tmp/chan-remote-build

.PHONY: all vectors load unload run-test remote clean
all: chan_test chan_window.dtbo

chan_test: chan_test.cpp $(COMMON)/dma_controller.hpp

# The two -W options: dtc cannot see the parent's address cells in an overlay, so it warns about a register layout that is right.
chan_window.dtbo: chan_window.dtso
	$(IN_CONTAINER) dtc -@ -I dts -O dtb -Wno-reg_format -Wno-avoid_default_addr_size -o chan_window.dtbo chan_window.dtso

vectors: build/chan_vectors.bin

build/chan_vectors.bin: tools/export_vectors.py ../channelizer/model/channelizer_model.py
	$(PYTHON) tools/export_vectors.py build/chan_vectors.bin

load: chan_window.dtbo $(COMMON)/load_overlay.sh
	ssh $(SSH_OPTS) $(BOARD) 'cat >/tmp/chan_window.dtbo' <chan_window.dtbo
	ssh $(SSH_OPTS) $(BOARD) 'cat >/tmp/load_overlay.sh' <$(COMMON)/load_overlay.sh
	ssh $(SSH_OPTS) $(BOARD) sh /tmp/load_overlay.sh /tmp/chan_window.dtbo chan-window

unload:
	ssh $(SSH_OPTS) $(BOARD) rmdir /sys/kernel/config/device-tree/overlays/chan-window

run-test: chan_test build/chan_vectors.bin
	ssh $(SSH_OPTS) $(BOARD) 'cat >/tmp/chan_test && chmod +x /tmp/chan_test' <chan_test
	ssh $(SSH_OPTS) $(BOARD) 'cat >/tmp/chan_vectors.bin' <build/chan_vectors.bin
	ssh $(SSH_OPTS) $(BOARD) /tmp/chan_test /tmp/chan_vectors.bin

remote: chan_test.cpp chan_window.dtso $(COMMON)/dma_controller.hpp
	@test -n "$(BUILD_HOST)" || { echo "Name the machine with the build image: make remote BUILD_HOST=host"; exit 1; }
	tar cf - -C $(CURDIR) chan_test.cpp chan_window.dtso -C $(COMMON) dma_controller.hpp | ssh $(BUILD_HOST) \
	    'rm -rf $(REMOTE_DIR) && mkdir -p $(REMOTE_DIR) && tar xf - -C $(REMOTE_DIR) && \
	     docker run --rm -u $$(id -u):$$(id -g) -v $(REMOTE_DIR):/work -w /work $(DOCKER_IMAGE):latest sh -c \
	       "riscv64-buildroot-linux-gnu-g++ $(CXXFLAGS) -o chan_test chan_test.cpp && \
	        dtc -@ -I dts -O dtb -Wno-reg_format -Wno-avoid_default_addr_size -o chan_window.dtbo chan_window.dtso"'
	ssh $(BUILD_HOST) 'tar cf - -C $(REMOTE_DIR) chan_test chan_window.dtbo' | tar xf -
	@ls -l chan_test chan_window.dtbo

clean:
	rm -rf chan_test chan_window.dtbo build
