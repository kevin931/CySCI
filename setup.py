import setuptools

VERSION = "0.1.0"

setuptools.setup(
    name = "cysci",
    version = VERSION,
    description = "Integrative single-cell analysis in Python",
    long_description_content_type = "text/markdown",
    long_description = open("README.md").read(),
    packages=["cysci"],
    python_requires=">=3.11",
    install_requires=[],
    test_requires=["pytest",
                   "pytest-cov",
                   "pytest-mock",
                   "coverage"],
    classifiers = [
        "Programming Language :: Python :: 3 :: Only",
        "Natural Language :: English"
    ]
)