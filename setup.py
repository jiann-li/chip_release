from __future__ import absolute_import, division, print_function

from setuptools import setup

setup(
    name="chip",
    version="1.0",
    description="rl framework for MindOn",
    keywords="Robotics, Reinforcement Learning",
    python_requires=">=3.11,<3.12",
    install_requires=[
        "numpy>=1.21.2",
        "open-clip-torch>=3.3.0",
        "Pillow",
        "termcolor",
        "pandas",
        "gym",
        "rl-games==1.6.1",
        "scikit-image>=0.25.2",
        "tqdm",
        "vector-quantize-pytorch",
    ],
    packages=["chip"],
)
