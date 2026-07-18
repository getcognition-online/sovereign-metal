from setuptools import setup, find_packages
import os

# Read the contents of README file
with open(os.path.join(os.path.dirname(__file__), "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="sovereign-metal",
    version="1.0.1",
    description="Lightweight, zero-dependency Python-to-Metal GPGPU advection engine & local transformer",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Antigravity",
    packages=find_packages(),
    package_data={
        "sovereign_metal": ["kernels.metal"],
    },
    include_package_data=True,
    install_requires=[
        "numpy",
        "pyobjc-core",
        "pyobjc-framework-Metal",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: MacOS",
    ],
    python_requires=">=3.8",
)
