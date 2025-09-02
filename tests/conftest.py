import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock
import torch
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def mock_config():
    """Create a mock configuration object."""
    config = Mock()
    config.max_seq_length = 300
    config.threshold = 10
    config.epochs = 100
    config.batch_size = 1
    config.d_vf = 512
    config.step_size = 1
    config.gamma = 0.8
    config.save_dir = "results/test/"
    return config


@pytest.fixture
def sample_tensor():
    """Create a sample tensor for testing."""
    return torch.randn(1, 3, 224, 224)


@pytest.fixture
def sample_numpy_array():
    """Create a sample numpy array for testing."""
    return np.random.randn(10, 10)


@pytest.fixture
def mock_device():
    """Mock torch device."""
    return torch.device('cpu')


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    model = MagicMock()
    model.eval.return_value = None
    model.train.return_value = None
    model.parameters.return_value = []
    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer for testing."""
    tokenizer = Mock()
    tokenizer.encode.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "sample text"
    tokenizer.vocab_size = 1000
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 2
    tokenizer.bos_token_id = 1
    return tokenizer


@pytest.fixture
def mock_dataloader():
    """Create a mock dataloader for testing."""
    sample_batch = {
        'images': torch.randn(1, 3, 224, 224),
        'reports': torch.randint(0, 100, (1, 50)),
        'ids': ['sample_id']
    }
    
    dataloader = Mock()
    dataloader.__iter__ = Mock(return_value=iter([sample_batch]))
    dataloader.__len__ = Mock(return_value=1)
    return dataloader


@pytest.fixture
def sample_medical_image_path(temp_dir):
    """Create a sample medical image file path."""
    image_path = temp_dir / "sample_ct.nii.gz"
    # Create an empty file to simulate a medical image
    image_path.touch()
    return str(image_path)


@pytest.fixture
def sample_report_text():
    """Create sample radiology report text."""
    return "The CT scan shows normal lung fields with no evidence of acute pathology. Heart size is within normal limits."


@pytest.fixture
def mock_metrics():
    """Create mock metrics for testing."""
    metrics = {
        'bleu_1': 0.85,
        'bleu_2': 0.75,
        'bleu_3': 0.65,
        'bleu_4': 0.55,
        'rouge_l': 0.70,
        'meteor': 0.60,
        'cider': 0.80
    }
    return metrics


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible testing."""
    torch.manual_seed(42)
    np.random.seed(42)


@pytest.fixture
def mock_optimizer():
    """Create a mock optimizer for testing."""
    optimizer = Mock()
    optimizer.zero_grad.return_value = None
    optimizer.step.return_value = None
    optimizer.state_dict.return_value = {}
    optimizer.load_state_dict.return_value = None
    return optimizer


@pytest.fixture
def mock_scheduler():
    """Create a mock learning rate scheduler for testing."""
    scheduler = Mock()
    scheduler.step.return_value = None
    scheduler.state_dict.return_value = {}
    scheduler.load_state_dict.return_value = None
    return scheduler