"""Use a Fast DDS shared-memory segment large enough for local RGB-D."""
import os
from pathlib import Path


def configure_local_rgbd():
    if not any(os.environ.get(name) for name in (
        "FASTRTPS_DEFAULT_PROFILES_FILE",
        "FASTDDS_DEFAULT_PROFILES_FILE",
        "FASTDDS_BUILTIN_TRANSPORTS",
    )):
        # ROS Jazzy's installed Fast DDS uses the legacy environment key.
        profile = Path(__file__).resolve().with_name("fastdds_camera.xml")
        os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = str(profile)
