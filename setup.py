from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="avlm-quantized",
    version="0.1.0",
    author="Oscar Dev",
    author_email="oscar.dev@example.com",
    description="Audio-Visual Language Model with Quantization Optimization",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/oscardev256/audio-visual-language-model-with-quantization-optimization",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "accelerate>=0.25.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.1",
    ],
    extras_require={
        "quantization": [
            "bitsandbytes>=0.41.0",
            "auto-gptq>=0.7.1",
            "optimum>=1.16.0",
        ],
        "serving": [
            "vllm>=0.5.0",
            "ray>=2.9.0",
            "prometheus-client>=0.19.0",
        ],
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "pre-commit>=3.5.0",
        ],
    },
)