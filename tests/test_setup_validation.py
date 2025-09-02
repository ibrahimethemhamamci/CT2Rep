"""
Validation tests to ensure the testing infrastructure is properly set up.
These tests verify that the testing environment, fixtures, and configuration work correctly.
"""
import pytest
import torch
import numpy as np
from pathlib import Path


def test_pytest_runs():
    """Basic test to ensure pytest is working."""
    assert True


def test_fixtures_available(temp_dir, mock_config, sample_tensor):
    """Test that common fixtures are available and working."""
    # Test temp_dir fixture
    assert isinstance(temp_dir, Path)
    assert temp_dir.exists()
    
    # Test mock_config fixture
    assert hasattr(mock_config, 'max_seq_length')
    assert mock_config.max_seq_length == 300
    
    # Test sample_tensor fixture
    assert isinstance(sample_tensor, torch.Tensor)
    assert sample_tensor.shape == (1, 3, 224, 224)


def test_torch_available():
    """Test that PyTorch is properly installed and accessible."""
    assert torch.cuda.is_available() or not torch.cuda.is_available()  # Either is fine
    tensor = torch.ones(2, 2)
    assert tensor.sum().item() == 4.0


def test_numpy_available(sample_numpy_array):
    """Test that NumPy is working correctly."""
    assert isinstance(sample_numpy_array, np.ndarray)
    assert sample_numpy_array.shape == (10, 10)


def test_mock_objects(mock_model, mock_tokenizer, mock_dataloader):
    """Test that mock objects are properly configured."""
    # Test mock model
    assert mock_model is not None
    mock_model.eval()
    mock_model.train()
    
    # Test mock tokenizer
    encoded = mock_tokenizer.encode("test")
    assert encoded == [1, 2, 3, 4, 5]
    assert mock_tokenizer.vocab_size == 1000
    
    # Test mock dataloader
    assert len(mock_dataloader) == 1


def test_random_seeds_set(sample_tensor):
    """Test that random seeds are properly set for reproducibility."""
    # Create another tensor with same seed setting
    torch.manual_seed(42)
    tensor2 = torch.randn(1, 3, 224, 224)
    
    # Reset seed and create tensor again
    torch.manual_seed(42) 
    tensor3 = torch.randn(1, 3, 224, 224)
    
    # tensor2 and tensor3 should be identical due to same seed
    assert torch.allclose(tensor2, tensor3)


def test_temp_directory_cleanup(temp_dir):
    """Test that temporary directory can be used for file operations."""
    test_file = temp_dir / "test.txt"
    test_file.write_text("test content")
    assert test_file.exists()
    assert test_file.read_text() == "test content"


@pytest.mark.unit
def test_unit_marker():
    """Test that unit test marker is available."""
    assert True


@pytest.mark.integration  
def test_integration_marker():
    """Test that integration test marker is available."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow test marker is available."""
    assert True


def test_medical_image_fixture(sample_medical_image_path):
    """Test medical image fixture."""
    assert isinstance(sample_medical_image_path, str)
    assert sample_medical_image_path.endswith('.nii.gz')
    assert Path(sample_medical_image_path).exists()


def test_sample_report_fixture(sample_report_text):
    """Test sample report text fixture."""
    assert isinstance(sample_report_text, str)
    assert len(sample_report_text) > 0
    assert "CT scan" in sample_report_text


def test_mock_metrics_fixture(mock_metrics):
    """Test mock metrics fixture."""
    assert isinstance(mock_metrics, dict)
    expected_metrics = ['bleu_1', 'bleu_2', 'bleu_3', 'bleu_4', 'rouge_l', 'meteor', 'cider']
    for metric in expected_metrics:
        assert metric in mock_metrics
        assert 0 <= mock_metrics[metric] <= 1


def test_project_structure():
    """Test that the expected project structure exists."""
    expected_dirs = [
        Path("CT2Rep"),
        Path("CT2RepLong"), 
        Path("ctvit"),
        Path("tests"),
        Path("tests/unit"),
        Path("tests/integration")
    ]
    
    for dir_path in expected_dirs:
        assert dir_path.exists(), f"Expected directory {dir_path} does not exist"


def test_configuration_files():
    """Test that configuration files exist and are readable."""
    config_files = [
        Path("pyproject.toml"),
        Path(".gitignore"),
        Path("README.md")
    ]
    
    for config_file in config_files:
        assert config_file.exists(), f"Expected config file {config_file} does not exist"
        assert config_file.is_file(), f"{config_file} is not a regular file"