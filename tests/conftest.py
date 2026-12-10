import os
import subprocess

import pytest


@pytest.fixture(scope="session")
def sandbox_container():
    image = os.environ.get("RUNSPACE_TEST_IMAGE")
    if not image:
        pytest.skip("Set RUNSPACE_TEST_IMAGE to run the Docker integration tests.")
    container = subprocess.check_output(
        ["docker", "run", "-d", "--rm", "--init", image, "sleep", "infinity"],
        text=True,
    ).strip()
    try:
        yield container
    finally:
        subprocess.run(["docker", "stop", container], check=True, capture_output=True)
