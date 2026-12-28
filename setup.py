"""Setup configuration for Etzah MCP Server"""

from setuptools import find_packages, setup

with open("README.md", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="etzah-mcp-server",
    version="5.0.0",
    author="lbds137",
    author_email="",
    description="MCP server for multi-model AI collaboration via OpenRouter",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/lbds137/etzah-mcp-server",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    python_requires=">=3.12",
    install_requires=[
        "python-dotenv>=0.19.0",
        # Both ends are tried: the tests ran on 3.0.0, and CI installs the newest 3.x
        "openai>=3.0.0,<4",
        "httpx>=0.25.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-asyncio>=0.21.0",
            "pytest-cov>=4.0",
            "ruff==0.16.8",
            "mypy>=1.0",
            "pre-commit>=3.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "etzah-mcp-server=etzah.main:main",
        ],
    },
)
