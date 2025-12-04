#!/usr/bin/env python3
"""
APEX-Lite Trading System - System Test

Simple test script to verify that all components are working correctly.
This script performs basic import tests and component initialization tests.

Author: APEX-Lite Team
Date: 2024
"""

import sys
import traceback
from pathlib import Path
import pandas as pd

# Add the project root to Python path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))


def test_imports():
    """Test that all main modules can be imported."""
    print("Testing imports...")
    
    try:
        # Test core imports
        print("   Testing core imports...")
        import apex_lite
        print("     apex_lite")
        
        # Test data module
        print("   Testing data module...")
        from apex_lite.data import DataManager, DataProcessor
        print("     DataManager, DataProcessor")
        
        # Test features module
        print("   Testing features module...")
        from apex_lite.features import FeaturePipeline, TechnicalIndicators
        print("     FeaturePipeline, TechnicalIndicators")
        
        # Test models module
        print("   Testing models module...")
        from apex_lite.models import (
            BaseExpert, BreakoutExpert, TrendExpert, 
            SimpleEnsemble, ModelTrainer
        )
        print("     BaseExpert, BreakoutExpert, TrendExpert, SimpleEnsemble, ModelTrainer")
        
        # Test risk module
        print("   Testing risk module...")
        from apex_lite.risk import RiskManager, PositionSizer, KillSwitch
        print("     RiskManager, PositionSizer, KillSwitch")
        
        # Test execution module
        print("   Testing execution module...")
        from apex_lite.execution import (
            OrderManager, PositionManager, BrokerInterface, SimulatedBroker
        )
        print("     OrderManager, PositionManager, BrokerInterface, SimulatedBroker")
        
        # Test backtest module
        print("   Testing backtest module...")
        from apex_lite.backtest import SimpleBacktest, PerformanceMetrics
        print("     SimpleBacktest, PerformanceMetrics")
        
        # Test main trading system
        print("   Testing trading system...")
        from apex_lite.trading_system import TradingSystem, TradingSystemConfig
        print("     TradingSystem, TradingSystemConfig")
        
        print("All imports successful!")
        return True
        
    except ImportError as e:
        print(f" Import error: {e}")
        traceback.print_exc()
        return False
    except Exception as e:
        print(f" Unexpected error during imports: {e}")
        traceback.print_exc()
        return False


def test_dependencies():
    """Test that all required dependencies are available."""
    print("\nTesting dependencies...")
    
    dependencies = [
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('scikit-learn', 'sklearn'),
        ('lightgbm', 'lightgbm'),
        ('yaml', 'yaml'),
        ('asyncio', 'asyncio'),
        ('dataclasses', 'dataclasses'),
        ('enum', 'enum'),
        ('typing', 'typing'),
        ('pathlib', 'pathlib'),
        ('datetime', 'datetime'),
        ('logging', 'logging'),
        ('json', 'json'),
        ('pickle', 'pickle'),
        ('warnings', 'warnings'),
        ('concurrent.futures', 'concurrent.futures'),
        ('threading', 'threading'),
        ('queue', 'queue'),
        ('time', 'time'),
        ('random', 'random'),
        ('math', 'math'),
        ('statistics', 'statistics'),
        ('collections', 'collections'),
        ('itertools', 'itertools'),
        ('functools', 'functools'),
        ('operator', 'operator'),
        ('copy', 'copy'),
        ('abc', 'abc')
    ]
    
    missing_deps = []
    
    for dep_name, import_name in dependencies:
        try:
            __import__(import_name)
            print(f"     {dep_name}")
        except ImportError:
            print(f"     {dep_name} - MISSING")
            missing_deps.append(dep_name)
        except Exception as e:
            print(f"      {dep_name} - Error: {e}")
            missing_deps.append(dep_name)
    
    if missing_deps:
        print(f"\n Missing dependencies: {', '.join(missing_deps)}")
        print("Please install missing dependencies with:")
        print("pip install -r requirements.txt")
        return False
    else:
        print("All dependencies available!")
        return True


def test_basic_functionality():
    """Test basic functionality of core components."""
    print("\nTesting basic functionality...")
    
    try:
        # Test DataManager initialization
        print("   Testing DataManager...")
        from apex_lite.data import DataManager
        data_manager = DataManager(data_path="test_data")
        print("     DataManager initialized")
        
        # Test FeaturePipeline initialization
        print("   Testing FeaturePipeline...")
        from apex_lite.features import FeaturePipeline
        from apex_lite.utils.config import Config
        config = Config()
        feature_pipeline = FeaturePipeline(config)
        print("     FeaturePipeline initialized")
        
        # Test RiskManager initialization
        print("   Testing RiskManager...")
        from apex_lite.risk import RiskManager
        risk_manager = RiskManager(config)
        print("     RiskManager initialized")
        
        # Test PositionSizer initialization
        print("   Testing PositionSizer...")
        from apex_lite.risk import PositionSizer
        position_sizer = PositionSizer(config)
        print("     PositionSizer initialized")
        
        # Test KillSwitch initialization
        print("   Testing KillSwitch...")
        from apex_lite.risk import KillSwitch
        kill_switch = KillSwitch(config)
        print("     KillSwitch initialized")
        
        # Test OrderManager initialization
        print("   Testing OrderManager...")
        from apex_lite.execution import OrderManager
        order_manager = OrderManager(config)
        print("     OrderManager initialized")
        
        # Test PositionManager initialization
        print("   Testing PositionManager...")
        from apex_lite.execution import PositionManager
        position_manager = PositionManager(config)
        print("     PositionManager initialized")
        
        # Test SimulatedBroker initialization
        print("   Testing SimulatedBroker...")
        from apex_lite.execution import SimulatedBroker, BrokerConfig
        broker_config = BrokerConfig(broker_name="sim")
        simulated_broker = SimulatedBroker(broker_config)
        print("     SimulatedBroker initialized")
        
        # Test SimpleBacktest initialization
        print("   Testing SimpleBacktest...")
        from apex_lite.backtest import SimpleBacktest
        from apex_lite.models import ModelTrainer
        model_trainer = ModelTrainer(config)
        backtest = SimpleBacktest(config, model_trainer)
        print("     SimpleBacktest initialized")
        
        # Test PerformanceMetrics initialization
        print("   Testing PerformanceMetrics...")
        from apex_lite.backtest import PerformanceMetrics
        from datetime import datetime
        # Create dummy data for PerformanceMetrics
        dummy_trades = []
        dummy_equity_curve = [(datetime.now(), 100000.0)]
        metrics = PerformanceMetrics(dummy_trades, dummy_equity_curve)
        print("     PerformanceMetrics initialized")
        
        # Test TradingSystemConfig
        print("   Testing TradingSystemConfig...")
        from apex_lite.trading_system import TradingSystemConfig, TradingMode
        ts_config = TradingSystemConfig(
            mode=TradingMode.BACKTEST,
            symbols=["BTCUSDT"],
            initial_capital=100000.0
        )
        print("     TradingSystemConfig created")
        
        print("All basic functionality tests passed!")
        return True
        
    except Exception as e:
        print(f" Error in basic functionality test: {e}")
        traceback.print_exc()
        return False


def test_configuration():
    """Test configuration loading."""
    print("\nTesting configuration...")
    
    try:
        import yaml
        
        # Check if config.yaml exists
        config_path = Path("config.yaml")
        if config_path.exists():
            print("   config.yaml found")
            
            # Try to load configuration
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            print("   Configuration loaded successfully")
            
            # Check for required sections
            required_sections = ['system', 'data', 'models', 'risk']
            for section in required_sections:
                if section in config:
                    print(f"     {section} section found")
                else:
                    print(f"    Warning: {section} section missing")
            
            return True
        else:
            print("  Warning: config.yaml not found (this is optional)")
            return True
            
    except Exception as e:
        print(f" Error testing configuration: {e}")
        return False


def test_directory_structure():
    """Test that the directory structure is correct."""
    print("\nTesting directory structure...")
    
    required_dirs = [
        'apex_lite',
        'apex_lite/data',
        'apex_lite/features', 
        'apex_lite/models',
        'apex_lite/risk',
        'apex_lite/execution',
        'apex_lite/backtest'
    ]
    
    required_files = [
        'apex_lite/__init__.py',
        'apex_lite/data/__init__.py',
        'apex_lite/features/__init__.py',
        'apex_lite/models/__init__.py',
        'apex_lite/risk/__init__.py',
        'apex_lite/execution/__init__.py',
        'apex_lite/backtest/__init__.py',
        'apex_lite/trading_system.py',
        'main.py'
    ]
    
    all_good = True
    
    # Check directories
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists() and path.is_dir():
            print(f"   {dir_path}/")
        else:
            print(f"   {dir_path}/ - MISSING")
            all_good = False
    
    # Check files
    for file_path in required_files:
        path = Path(file_path)
        if path.exists() and path.is_file():
            print(f"   {file_path}")
        else:
            print(f"   {file_path} - MISSING")
            all_good = False
    
    if all_good:
        print(" Directory structure is correct!")
    else:
        print(" Some directories or files are missing!")
    
    return all_good


def test_feature_schema_contract():
    """Verify feature schema consistency between artifacts and processed data."""
    print("\nTesting feature schema contract...")
    try:
        # Load one processed feature set and expected names
        feature_paths = [
            str(project_root / 'data' / 'processed' / 'BTCUSDT_features.parquet'),
            str(project_root / 'data' / 'processed' / 'ETHUSDT_features.parquet')
        ]
        name_paths = [
            str(project_root / 'data' / 'processed' / 'BTCUSDT_feature_names.txt'),
            str(project_root / 'data' / 'processed' / 'ETHUSDT_feature_names.txt')
        ]
        df = None
        for p in feature_paths:
            if Path(p).exists():
                df = pd.read_parquet(p)
                break
        expected = None
        for p in name_paths:
            if Path(p).exists():
                with open(p, 'r', encoding='utf-8') as f:
                    expected = [line.strip() for line in f.readlines() if line.strip()]
                break
        if df is None or expected is None:
            print("  Files for schema verification not found")
            return False
        actual = list(df.columns)
        missing = [f for f in expected if f not in actual]
        extra = [f for f in actual if f not in expected]
        if not missing and not extra and actual[:10] == expected[:10]:
            print("  Schema: PASSED")
            return True
        print("  Schema: FAILED")
        if missing:
            print(f"    Missing: {missing[:10]}{' ...' if len(missing)>10 else ''}")
        if extra:
            print(f"    Extra: {extra[:10]}{' ...' if len(extra)>10 else ''}")
        return False
    except Exception as e:
        print(f"  Exception during schema test: {e}")
        return False


def main():
    """Run all tests."""
    print("APEX-Lite Trading System - System Test")
    print("======================================")
    
    tests = [
        ("Directory Structure", test_directory_structure),
        ("Dependencies", test_dependencies),
        ("Imports", test_imports),
        ("Basic Functionality", test_basic_functionality),
        ("Configuration", test_configuration),
        ("Feature Schema", test_feature_schema_contract)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running {test_name} Test")
        print(f"{'='*50}")
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f" {test_name} test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print(f"{'='*50}")
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "PASSED" if result else "FAILED"
        print(f"{test_name:<20} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n All tests passed! APEX-Lite is ready to use.")
        print("\nNext steps:")
        print("1. Run 'python main.py --mode backtest --symbols BTCUSDT' for a simple backtest")
        print("2. Run 'python example_usage.py' to see more examples")
        print("3. Check the README.md for detailed usage instructions")
        return 0
    else:
        print(f"\nWarning: {total - passed} test(s) failed. Please fix the issues before using APEX-Lite.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)