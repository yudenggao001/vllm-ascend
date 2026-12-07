# SPDX-License-Identifier: Apache-2.0
"""vLLM general plugin entry point."""

from infer_turbo.platform import register_communicator


def register() -> None:
    register_communicator()
