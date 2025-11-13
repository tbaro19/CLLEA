"""
Setup script for MAP-Elites-Driven Complementary Label Refinement.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the contents of README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding='utf-8')

setup(
    name='map-elites-clr',
    version='1.0.0',
    author='Thai Bao Huynh',
    author_email='23520105@gm.uit.edu.vn',
    description='MAP-Elites-Driven Complementary Label Refinement under Weak Supervision',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/map-elites-clr',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'torch>=2.0.0',
        'torchvision>=0.15.0',
        'numpy>=1.24.0',
        'scipy>=1.10.0',
        'pandas>=2.0.0',
        'Pillow>=9.5.0',
        'scikit-learn>=1.3.0',
        'matplotlib>=3.7.0',
        'seaborn>=0.12.0',
        'plotly>=5.14.0',
        'tqdm>=4.65.0',
        'PyYAML>=6.0',
        'joblib>=1.3.0',
        'tensorboard>=2.13.0',
        'opencv-python>=4.8.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.3.0',
            'pytest-cov>=4.1.0',
            'black>=23.0.0',
            'flake8>=6.0.0',
            'mypy>=1.0.0',
        ],
        'wandb': [
            'wandb>=0.15.0',
        ]
    },
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.8',
    entry_points={
        'console_scripts': [
            'map-elites-clr=src.main:main',
        ],
    },
    keywords='machine-learning deep-learning evolutionary-computation quality-diversity complementary-learning weak-supervision',
)