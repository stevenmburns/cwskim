"""Builds the optional C++ extension cwskim._accel (see src/cwskim/accel.py).

If it can't be built (no compiler, no Python headers), the install goes on
without it and cwskim runs on NumPy alone, as momwire does.
"""
from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    def run(self):
        try:
            super().run()
        except Exception as e:  # noqa: BLE001 - any build failure leaves the NumPy path
            print(f"warning: cwskim._accel not built ({e}); cwskim will use NumPy only")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as e:  # noqa: BLE001
            print(f"warning: cwskim._accel not built ({e}); cwskim will use NumPy only")


setup(
    ext_modules=[Pybind11Extension("cwskim._accel", ["src/cwskim/_accel.cpp"], cxx_std=17,
                                   depends=["src/cwskim/third_party/pocketfft/pocketfft_hdronly.h"],
                                   extra_compile_args=["-O3", "-ffp-contract=off"])],
    cmdclass={"build_ext": OptionalBuildExt},
)
