import os
import sys
import warnings

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def smoke_system(tmp_path_factory):
    """One trained smoke system shared by the tests that need a checkpoint."""
    from bastion.config import smoke_config
    from bastion.data.dataset import load_dataset
    from bastion.training.pipeline import train_system

    warnings.filterwarnings("ignore")
    directory = tmp_path_factory.mktemp("smoke_system")
    config = smoke_config(str(directory))
    dataset = load_dataset(config.data)
    system = train_system(config, dataset, verbose=False)
    system.save(str(directory))
    return system, dataset, str(directory)
