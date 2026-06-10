"""Build Bifrost: compiles HIP kernels and PyBind11 extension."""

import os
import subprocess
import sys
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


ROCM_PATH = os.environ.get("ROCM_PATH", "/opt/rocm")
GFX_ARCH  = "gfx1201"   # RX 9070 XT


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        build_dir = Path(self.build_temp) / "cmake_build"
        build_dir.mkdir(parents=True, exist_ok=True)

        ext_dir = Path(self.get_ext_fullpath(ext.name)).parent.resolve()
        ext_dir.mkdir(parents=True, exist_ok=True)

        cmake_args = [
            f"-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={ROCM_PATH}",
            f"-DGFX_ARCH={GFX_ARCH}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={ext_dir}",
        ]

        build_args = ["--build", ".", "--config", "Release", f"-j{os.cpu_count()}"]

        src_dir = Path(__file__).parent.resolve()
        subprocess.run(["cmake", str(src_dir)] + cmake_args, cwd=build_dir, check=True)
        subprocess.run(["cmake"] + build_args, cwd=build_dir, check=True)


setup(
    name="bifrost",
    version="0.1.0",
    author="abyssalpoato",
    description="AMD gfx1201 (RX 9070 XT) GPU compute library for transformer training",
    long_description=open("README.md").read(),
    packages=["bifrost"],
    ext_modules=[Extension("bifrost.bifrost_cuda", sources=[])],
    cmdclass={"build_ext": CMakeBuild},
    python_requires=">=3.10",
    install_requires=["numpy"],
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
    ],
)
