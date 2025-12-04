#!/usr/bin/env python3
"""
APEX-Lite Backtest Script
Executa backtest completo usando modelos treinados e sistema de gating
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

# Add project root to sys.path para permitir import de apex_lite
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from apex_lite.utils.config import load_config
from apex_lite.models.ensemble import SimpleEnsemble
from apex_lite.backtest.simple_backtest import SimpleBacktest
from apex_lite.backtest.performance_metrics import PerformanceMetrics
from apex_lite.features.technical_features import TechnicalFeatures
from apex_lite.ingest.binance_vision import BinanceVisionDownloader
from apex_lite.utils.logger import setup_logger
from apex_lite.utils.math_utils import calculate_atr


def load_trained_ensemble(config) -> SimpleEnsemble:
    """Load trained ensemble model
    
    Args:
        config: Configuration object
    
    Returns:
        Loaded ensemble model
    """
    logger = setup_logger(__name__)
    
    ensemble = SimpleEnsemble(config)
    
    # Try to load saved ensemble
    if ensemble.load_ensemble():
        logger.info("Ensemble model loaded from disk")
        return ensemble
    
    # If no saved ensemble, try to load individual experts
    if ensemble.breakout_expert.load_model() and ensemble.trend_expert.load_model():
        ensemble.is_fitted = True
        logger.info("Individual expert models loaded")
        return ensemble
    
    raise FileNotFoundError("No trained models found. Please run train_models.py first.")


def prepare_backtest_data(symbol: str, config, start_date: str = None, 
                         end_date: str = None) -> tuple:
    """Prepare data for backtesting
    
    Args:
        symbol: Trading symbol
        config: Configuration object
        start_date: Start date for backtest (YYYY-MM-DD)
        end_date: End date for backtest (YYYY-MM-DD)
    
    Returns:
        Tuple of (ohlcv_data, features_data)
    """
    logger = setup_logger(__name__)
    logger.info(f"Preparando dados de backtest para {symbol}")
    
    # Load OHLCV data
    downloader = BinanceVisionDownloader(config)
    ohlcv_data = downloader.load_processed_data(symbol)
    
    if ohlcv_data.empty:
        raise ValueError(f"No OHLCV data found for {symbol}")
    
    # Filter by date range if specified
    if start_date:
        ohlcv_data = ohlcv_data[ohlcv_data.index >= start_date]
    
    if end_date:
        ohlcv_data = ohlcv_data[ohlcv_data.index <= end_date]
    
    logger.info(f"Período: {ohlcv_data.index.min()} até {ohlcv_data.index.max()}")
    logger.info(f"{symbol}: {len(ohlcv_data)} registros para backtest")
    
    # Generate features for backtest
    tech_features = TechnicalFeatures(config)
    
    logger.info(f"{symbol}: Gerando features para backtest...")
    price_features = tech_features.generate_price_features(ohlcv_data)
    tech_indicators = tech_features.generate_technical_indicators(ohlcv_data)
    volume_features = tech_features.generate_volume_features(ohlcv_data)
    regime_features = tech_features.generate_regime_features(ohlcv_data)
    micro_features = tech_features.generate_microstructure_features(ohlcv_data)
    all_features = pd.concat([
        price_features,
        tech_indicators,
        volume_features,
        regime_features,
        micro_features
    ], axis=1)
    all_features = all_features.loc[:, ~all_features.columns.duplicated()]
    all_features = all_features.fillna(0)
    logger.info(f"{symbol}: {len(all_features.columns)} features geradas")
    return ohlcv_data, all_features


def generate_trading_signals(features_data: pd.DataFrame, ensemble: SimpleEnsemble,
                           config) -> pd.DataFrame:
    """Generate trading signals using ensemble model
    
    Args:
        features_data: Features DataFrame
        ensemble: Trained ensemble model
        config: Configuration object
    
    Returns:
        DataFrame with trading signals
    """
    logger = setup_logger(__name__)
    logger.info("Gerando sinais de trading...")
    
    # If no features data available, return empty DataFrame early
    if features_data.empty:
        logger.warning("No features data available for signal generation")
        return pd.DataFrame()
    
    # Get ensemble predictions
    predictions = ensemble.predict(features_data)
    probabilities = ensemble.predict_proba(features_data)
    
    # Get individual expert predictions for analysis
    breakout_proba = ensemble.breakout_expert.predict_proba(features_data)
    trend_proba = ensemble.trend_expert.predict_proba(features_data)
    
    # Create signals DataFrame
    signals_df = pd.DataFrame({
        'prediction': predictions,
        'prob_sell': probabilities[:, 0],  # Class -1
        'prob_hold': probabilities[:, 1],  # Class 0
        'prob_buy': probabilities[:, 2],   # Class 1
        'breakout_prob_buy': breakout_proba[:, 2],
        'trend_prob_buy': trend_proba[:, 2],
        'ensemble_confidence': np.max(probabilities, axis=1)
    }, index=features_data.index)
    
    # Apply confidence threshold
    confidence_threshold = config.models.ensemble.confidence_threshold
    
    # Filter signals by confidence
    low_confidence = signals_df['ensemble_confidence'] < confidence_threshold
    signals_df.loc[low_confidence, 'prediction'] = 0  # Hold when low confidence
    
    # Generate trading signals
    signals_df['signal'] = 0  # Default: no signal
    
    # Buy signals (prediction = 1)
    buy_mask = signals_df['prediction'] == 1
    signals_df.loc[buy_mask, 'signal'] = 1
    
    # Sell signals (prediction = -1)
    sell_mask = signals_df['prediction'] == -1
    signals_df.loc[sell_mask, 'signal'] = -1
    
    # Signal statistics
    signal_counts = signals_df['signal'].value_counts().sort_index()
    logger.info(f"Sinais gerados: {dict(signal_counts)}")
    
    confidence_stats = signals_df['ensemble_confidence'].describe()
    logger.info(f"Confiança média: {confidence_stats['mean']:.3f}")
    
    return signals_df


def run_backtest_for_symbol(symbol: str, ohlcv_data: pd.DataFrame,
                            signals_df: pd.DataFrame, config, ensemble) -> dict:
    """Run backtest for a single symbol
    
    Args:
        symbol: Trading symbol
        ohlcv_data: OHLCV data
        signals_df: Trading signals
        config: Configuration object
    
    Returns:
        Backtest results dictionary
    """
    logger = setup_logger(__name__)
    logger.info(f"Executando backtest para {symbol}...")
    
    # Adapter para compatibilidade com SimpleBacktest (espera ModelTrainer)
    class _EnsembleAdapter:
        """Adapter que gera features a partir de OHLCV e delega ao ensemble."""

        def __init__(self, ens, cfg):
            self._ens = ens
            self._tech = TechnicalFeatures(cfg)

        def predict(self, ohlcv: pd.DataFrame):
            # Gerar features completas a partir de OHLCV
            price_features = self._tech.generate_price_features(ohlcv)
            tech_indicators = self._tech.generate_technical_indicators(ohlcv)
            volume_features = self._tech.generate_volume_features(ohlcv)
            regime_features = self._tech.generate_regime_features(ohlcv)
            micro_features = self._tech.generate_microstructure_features(ohlcv)
            features = pd.concat([
                price_features,
                tech_indicators,
                volume_features,
                regime_features,
                micro_features
            ], axis=1)
            features = features.loc[:, ~features.columns.duplicated()].fillna(0)

            # Predições via ensemble
            preds, conf, expert_info = self._ens.predict_with_confidence(features)
            return preds, conf, expert_info

    model_trainer = _EnsembleAdapter(ensemble, config)

    # Initialize backtest com model_trainer
    backtest = SimpleBacktest(config, model_trainer)

    # Run backtest
    results = backtest.run_backtest(
        data=ohlcv_data
    )
    
    if not results:
        logger.error(f"Backtest falhou para {symbol}")
        return {}
    
    return results


def save_backtest_results(results_dict: dict, config, symbols: list):
    """Save comprehensive backtest results
    
    Args:
        results_dict: Dictionary with results for each symbol
        config: Configuration object
        symbols: List of symbols tested
    """
    logger = setup_logger(__name__)
    
    # Create results directory
    results_dir = Path(config.get_artifacts_path()) / "backtest_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Determine confidence threshold from configuration
    confidence_threshold = None
    try:
        ensemble_cfg = config.models.ensemble
        if isinstance(ensemble_cfg, dict):
            confidence_threshold = ensemble_cfg.get('confidence_threshold')
        else:
            confidence_threshold = getattr(ensemble_cfg, 'confidence_threshold', None)
    except AttributeError:
        pass
    
    # Save individual symbol results
    for symbol in symbols:
        if symbol in results_dict and results_dict[symbol]:
            symbol_results = results_dict[symbol]
            
            # Save trades
            if 'trades' in symbol_results and not symbol_results['trades'].empty:
                trades_path = results_dir / f"{symbol}_trades_{timestamp}.csv"
                symbol_results['trades'].to_csv(trades_path, index=False)
                logger.info(f" {symbol}: Trades salvos em {trades_path}")
            
            # Save portfolio value
            if 'portfolio_value' in symbol_results and not symbol_results['portfolio_value'].empty:
                portfolio_path = results_dir / f"{symbol}_portfolio_{timestamp}.csv"
                symbol_results['portfolio_value'].to_csv(portfolio_path)
                logger.info(f" {symbol}: Portfolio salvos em {portfolio_path}")
    
    # Create summary report
    summary_report = {
        'backtest_timestamp': datetime.now().isoformat(),
        'symbols': symbols,
        'config_summary': {
            'initial_capital': config.backtest.initial_capital,
            'commission': config.backtest.commission,
            'slippage': config.backtest.slippage,
            'confidence_threshold': confidence_threshold
        },
        'results_summary': {}
    }
    
    # Add summary metrics for each symbol
    for symbol in symbols:
        if symbol in results_dict and results_dict[symbol]:
            symbol_results = results_dict[symbol]
            
            if 'performance_metrics' in symbol_results:
                metrics = symbol_results['performance_metrics']
                summary_report['results_summary'][symbol] = {
                    'total_return': metrics.get('total_return', 0),
                    'sharpe_ratio': metrics.get('sharpe_ratio', 0),
                    'max_drawdown': metrics.get('max_drawdown', 0),
                    'win_rate': metrics.get('win_rate', 0),
                    'total_trades': metrics.get('total_trades', 0),
                    'avg_trade_return': metrics.get('avg_trade_return', 0)
                }
    
    # Save summary report
    summary_path = results_dir / f"backtest_summary_{timestamp}.json"
    with open(summary_path, 'w') as f:
        json.dump(summary_report, f, indent=2, default=str)
    
    logger.info(f" Resumo do backtest salvo em {summary_path}")


def main():
    """Main backtest function"""
    logger = setup_logger(__name__)
    logger.info(" Iniciando backtest APEX-Lite")
    
    # Load configuration
    try:
        config = load_config("config.yaml")
        logger.info(" Configuração carregada")
    except Exception as e:
        logger.error(f" Erro ao carregar configuração: {e}")
        return False
    
    # Load trained ensemble
    try:
        ensemble = load_trained_ensemble(config)
        logger.info(" Modelos carregados")
        logger.info(f" Expert weights: {ensemble.expert_weights}")
    except Exception as e:
        logger.error(f" Erro ao carregar modelos: {e}")
        logger.error("Execute train_models.py primeiro para treinar os modelos")
        return False
    
    # Define backtest parameters
    symbols = ['BTCUSDT', 'ETHUSDT']

    # Downloader para obter faixa disponível por símbolo
    downloader = BinanceVisionDownloader(config)

    # Por padrão, usar últimos 180 dias dentro do range disponível
    # Será ajustado por símbolo usando get_available_data_range
    # Valores placeholder (serão sobrescritos por símbolo)
    end_date_global = datetime.now().strftime('%Y-%m-%d')
    start_date_global = (datetime.now() - timedelta(days=180)).strftime('%Y-%m-%d')

    logger.info(f" Símbolos: {symbols}")

    # Run backtest for each symbol
    results_dict = {}
    
    for symbol in symbols:
        try:
            logger.info(f"\n Processando {symbol}...")

            # Ajustar janela de datas ao range disponível
            available = downloader.get_available_data_range(symbol)
            if available:
                avail_start_str, avail_end_str = available
                avail_start = pd.to_datetime(avail_start_str)
                avail_end = pd.to_datetime(avail_end_str)
                # Janela alvo: últimos 180 dias do dado disponível
                desired_start = avail_end - pd.Timedelta(days=180)
                start_date = max(avail_start, desired_start).strftime('%Y-%m-%d')
                end_date = avail_end.strftime('%Y-%m-%d')
                logger.info(f" Período do backtest para {symbol}: {start_date} até {end_date}")
            else:
                # Fallback: usar janela global
                start_date = start_date_global
                end_date = end_date_global
                logger.info(f" Período do backtest (fallback) para {symbol}: {start_date} até {end_date}")
            
            # Prepare data
            ohlcv_data, features_data = prepare_backtest_data(
                symbol, config, start_date, end_date
            )
            
            # Generate signals
            signals_df = generate_trading_signals(features_data, ensemble, config)
            
            # Run backtest
            symbol_results = run_backtest_for_symbol(
                symbol, ohlcv_data, signals_df, config, ensemble
            )
            
            results_dict[symbol] = symbol_results
            
            if symbol_results:
                logger.info(f" {symbol}: Backtest concluído")
            else:
                logger.warning(f" {symbol}: Backtest sem resultados")
                
        except Exception as e:
            logger.error(f" Erro no backtest para {symbol}: {e}")
            import traceback
            traceback.print_exc()
            results_dict[symbol] = {}

    # Save results
    save_backtest_results(results_dict, config, symbols)
    
    # Final summary
    logger.info(f"\n RESUMO FINAL DO BACKTEST:")
    
    successful_backtests = 0
    total_return_sum = 0
    
    for symbol in symbols:
        if symbol in results_dict and results_dict[symbol]:
            if 'performance_metrics' in results_dict[symbol]:
                metrics = results_dict[symbol]['performance_metrics']
                total_return = metrics.get('total_return', 0)
                sharpe_ratio = metrics.get('sharpe_ratio', 0)
                max_drawdown = metrics.get('max_drawdown', 0)
                
                logger.info(f" {symbol}:")
                logger.info(f"   Return: {total_return:.2%}")
                logger.info(f"   Sharpe: {sharpe_ratio:.3f}")
                logger.info(f"   Max DD: {max_drawdown:.2%}")
                
                successful_backtests += 1
                total_return_sum += total_return
    
    if successful_backtests > 0:
        avg_return = total_return_sum / successful_backtests
        logger.info(f"\n Retorno médio: {avg_return:.2%}")
        logger.info(f" Backtests bem-sucedidos: {successful_backtests}/{len(symbols)}")
    
    logger.info("\n Backtest APEX-Lite concluído!")
    logger.info("\n Resultados salvos em: apex_lite/artifacts/backtest_results/")
    
    return successful_backtests > 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)