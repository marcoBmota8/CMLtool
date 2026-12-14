#!/usr/bin/env python

"""The setup script."""

from setuptools import setup, find_packages

with open('README.md') as readme_file:
    readme = readme_file.read()

with open('HISTORY.rst') as history_file:
    history = history_file.read()

requirements = ['Click>=7.0', ]

test_requirements = [ ]

setup(
    author="Marco Barbero Mota",
    author_email='marco.barbero.mota@vanderbilt.edu',
    python_requires='>=3.6',
    classifiers=[
        'Development Status :: 2 - Pre-Alpha',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License',
        'Natural Language :: English',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.6',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
    ],
    description="Useful tools for computational medicine lab projects",
    entry_points={
        'console_scripts': [
            'CML_tool=CML_tool.cli:main',
        ],
    },
    install_requires=requirements,
    license="MIT license",
    long_description=readme,
    long_description_content_type="text/markdown",
    include_package_data=True,
    keywords='CML_tool',
    name='CML_tool',
    packages=find_packages(include=['CML_tool', 'CML_tool.*']),
    test_suite='tests',
    tests_require=test_requirements,
    url='https://github.com/marcoBmota8/CML_tool',
    version='2.1.0',
    zip_safe=False,
)
