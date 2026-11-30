# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/gpu-mode/kernelbot/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                |    Stmts |     Miss |   Cover |   Missing |
|---------------------------------------------------- | -------: | -------: | ------: | --------: |
| src/libkernelbot/\_\_init\_\_.py                    |        0 |        0 |    100% |           |
| src/libkernelbot/application\_validation.py         |      141 |       50 |     65% |26, 42-45, 51-61, 64-71, 81, 89, 108-119, 122-124, 147, 150, 161, 169, 175, 203-223, 244, 249, 317-325 |
| src/libkernelbot/backend.py                         |      109 |       15 |     86% |43-44, 70, 119-126, 261, 268-270, 300-302 |
| src/libkernelbot/background\_submission\_manager.py |      266 |       58 |     78% |39, 41-43, 45, 48, 50, 55, 64-70, 85-86, 89, 99, 111, 172-173, 183, 256-257, 261-271, 288-289, 335-342, 354-356, 365-367, 370-373, 387-392, 419-421, 438-439, 458-459 |
| src/libkernelbot/consts.py                          |       71 |        1 |     99% |        50 |
| src/libkernelbot/db\_types.py                       |       15 |        1 |     93% |         7 |
| src/libkernelbot/hf\_export.py                      |       77 |        4 |     95% |62, 84, 150, 179 |
| src/libkernelbot/inline\_artifacts.py               |      151 |        5 |     97% |36, 52, 68, 140, 190 |
| src/libkernelbot/kernelguard.py                     |       97 |       44 |     55% |46-48, 52-53, 57-58, 66-71, 75-78, 82-118, 128, 156-159 |
| src/libkernelbot/leaderboard\_db.py                 |      529 |       88 |     83% |68, 103, 435-445, 719, 766-767, 818, 853-854, 865-880, 899-900, 949, 981, 993, 1021, 1211-1213, 1227, 1316-1341, 1557-1576, 1756-1780, 1792-1831, 1838-1859, 1866-1873, 1889-1898, 1907-1917, 1925-1935, 1943-1952, 1975 |
| src/libkernelbot/problem\_sync.py                   |      128 |      105 |     18% |72-101, 121-206, 235-302 |
| src/libkernelbot/profiling.py                       |       26 |        1 |     96% |        33 |
| src/libkernelbot/python\_precompile.py              |      124 |       20 |     84% |30, 32, 52, 55, 83, 88-105, 121-123, 164, 169 |
| src/libkernelbot/report.py                          |      269 |        9 |     97% |75, 326, 345, 356, 395, 422, 429-430, 437 |
| src/libkernelbot/submission.py                      |      152 |       15 |     90% |19, 60, 78-83, 90, 115-122 |
| src/libkernelbot/task.py                            |      131 |        8 |     94% |37, 79, 134, 139-141, 184, 247 |
| src/libkernelbot/utils.py                           |      104 |       11 |     89% |49-50, 64-69, 89-91 |
| src/libkernelbot/validation\_runtime.py             |       62 |        8 |     87% |37, 49, 54, 70, 72, 74, 111-112 |
| **TOTAL**                                           | **2452** |  **443** | **82%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/gpu-mode/kernelbot/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/gpu-mode/kernelbot/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/gpu-mode/kernelbot/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/gpu-mode/kernelbot/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fgpu-mode%2Fkernelbot%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/gpu-mode/kernelbot/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.