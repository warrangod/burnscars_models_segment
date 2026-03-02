"""
Test script to verify Prithvi setup
ทดสอบว่าติดตั้งและตั้งค่าถูกต้องหรือไม่
"""

import sys
import importlib


def test_imports():
    """Test if all required packages can be imported"""
    print("="*80)
    print("Testing Package Imports")
    print("="*80)

    required_packages = [
        ('rasterio', 'Rasterio'),
        ('numpy', 'NumPy'),
        ('yaml', 'PyYAML'),
        ('torch', 'PyTorch'),
        ('cv2', 'OpenCV'),
        ('albumentations', 'Albumentations'),
    ]

    optional_packages = [
        ('terratorch', 'TerraTorch'),
        ('pytorch_lightning', 'PyTorch Lightning'),
    ]

    all_good = True

    # Test required packages
    print("\nRequired packages:")
    for module_name, display_name in required_packages:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"  ✓ {display_name:20s} - version {version}")
        except ImportError as e:
            print(f"  ✗ {display_name:20s} - NOT FOUND")
            print(f"    Error: {e}")
            all_good = False

    # Test optional packages
    print("\nOptional packages:")
    for module_name, display_name in optional_packages:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"  ✓ {display_name:20s} - version {version}")
        except ImportError:
            print(f"  ⚠ {display_name:20s} - not installed (needed for training/advanced features)")

    return all_good


def test_cuda():
    """Test CUDA availability"""
    print("\n" + "="*80)
    print("Testing CUDA/GPU")
    print("="*80)

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        print(f"\nCUDA available: {cuda_available}")

        if cuda_available:
            print(f"CUDA version: {torch.version.cuda}")
            print(f"Number of GPUs: {torch.cuda.device_count()}")

            for i in range(torch.cuda.device_count()):
                print(f"\nGPU {i}:")
                print(f"  Name: {torch.cuda.get_device_name(i)}")
                print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
        else:
            print("⚠ CUDA not available - will use CPU (slower)")

        return True

    except Exception as e:
        print(f"✗ Error testing CUDA: {e}")
        return False


def test_project_structure():
    """Test project directory structure"""
    print("\n" + "="*80)
    print("Testing Project Structure")
    print("="*80)

    from pathlib import Path

    required_dirs = [
        'src',
        'data',
        'data/processed',
        'data/chips',
        'data/labels',
        'outputs',
        'outputs/predictions',
        'outputs/models',
    ]

    required_files = [
        'config.yaml',
        'requirements.txt',
        'README.md',
        'src/data_preprocessing.py',
        'src/tiling.py',
        'src/inference.py',
        'src/train.py',
        'src/visualize.py',
    ]

    all_good = True

    print("\nDirectories:")
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ✗ {dir_path} - NOT FOUND")
            all_good = False

    print("\nFiles:")
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print(f"  ✓ {file_path}")
        else:
            print(f"  ✗ {file_path} - NOT FOUND")
            all_good = False

    return all_good


def test_sentinel2_access():
    """Test access to Sentinel-2 data"""
    print("\n" + "="*80)
    print("Testing Sentinel-2 Data Access")
    print("="*80)

    from pathlib import Path

    test_paths = [
        "/fs7/sentinel2/tiles/47/P/QQ",
        "/fs2/sentinel2/tiles",
    ]

    found_any = False

    for path_str in test_paths:
        path = Path(path_str)
        if path.exists():
            print(f"  ✓ {path_str} - accessible")
            found_any = True

            # Try to list some contents
            try:
                contents = list(path.glob("*.SAFE"))
                if contents:
                    print(f"    Found {len(contents)} .SAFE directories")
                    print(f"    Example: {contents[0].name}")
            except:
                pass
        else:
            print(f"  ✗ {path_str} - not accessible")

    if not found_any:
        print("\n⚠ Warning: Cannot access Sentinel-2 data directories")
        print("  Make sure you're running on the correct server")

    return found_any


def test_config():
    """Test config file"""
    print("\n" + "="*80)
    print("Testing Configuration")
    print("="*80)

    try:
        import yaml

        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)

        print("\nConfig sections:")
        for section in config.keys():
            print(f"  ✓ {section}")

        # Test key values
        print("\nKey settings:")
        model_name = config.get('model', {}).get('name', 'NOT SET')
        print(f"  Model: {model_name}")

        chip_size = config.get('data', {}).get('chip_size', 'NOT SET')
        print(f"  Chip size: {chip_size}")

        return True

    except Exception as e:
        print(f"✗ Error reading config: {e}")
        return False


def main():
    print("\n" + "="*80)
    print("PRITHVI BURN SCAR DETECTION - SETUP TEST")
    print("="*80)

    results = {
        'imports': test_imports(),
        'cuda': test_cuda(),
        'structure': test_project_structure(),
        'sentinel2': test_sentinel2_access(),
        'config': test_config(),
    }

    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)

    all_passed = all(results.values())

    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {test_name.capitalize():15s}: {status}")

    print("\n" + "="*80)

    if all_passed:
        print("✓ All tests passed! Ready to use Prithvi.")
        print("\nNext steps:")
        print("  1. Read QUICKSTART.md for usage examples")
        print("  2. Run example_pipeline.sh to test full pipeline")
        print("  3. Start processing your Sentinel-2 data")
    else:
        print("⚠ Some tests failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("  - Install missing packages: pip install -r requirements.txt")
        print("  - Make sure you're on the correct server with data access")
        print("  - Check that all source files are present")

    print("="*80)

    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
