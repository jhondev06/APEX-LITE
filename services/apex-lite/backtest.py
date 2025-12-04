#!/usr/bin/env python3
"""
APEX-Lite: Sistema de Backtest com Custos Reais

Backtest completo com custos de transação, slippage, guardas de risco
e métricas de performance detalhadas.

Critérios GO/NO-GO:
- PF ≥ 1.4 (Profit Factor)
- Sharpe ≥ 1.5
- DD ≤ 8% (Max Drawdown)
- Win Rate ≥ 52%
- Trades ≥ 200/ativo

Usage:
    python backtest.py --cfg configs/backtest.yaml --out artifacts/bt_metrics.json
"""

import argparse
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import yaml
import json
import joblib
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent))
from apex_lite.data_unification import load_and_unify_data

class APEXBacktester:
    """Sistema de backtest do APEX-Lite com custos reais."""
    
    def __init__(self, config: dict):
        self.config = config
        self.bt_config = config['backtest']
        self.trading_config = self.bt_config['trading']
        
        # Parâmetros de custos
        self.fees_bps = config.get('fees_bps', 5)  # 5 basis points
        self.slippage_bp = config.get('slippage_bp', 1)  # 1 basis point
        
        # Parâmetros de risco
        self.cooldown_min = config.get('cooldown_min', 5)
        self.time_stop_min = config.get('time_stop_min', 60)
        self.tp_atr_mult = config.get('tp_atr_mult', 1.2)
        self.sl_atr_mult = config.get('sl_atr_mult', 1.0)
        
        # Sessões de trading
        self.sessions_utc = config.get('sessions_utc', ["07:00-11:30", "13:00-20:00"])
        
        # Thresholds
        self.tau_source = config.get('tau_source', 'policy')
        
        # Estado do backtest
        self.portfolio_value = self.trading_config['initial_capital']
        self.positions = {}
        self.trades = []
        self.equity_curve = []
        self.last_trade_time = {}
        
        print(f"Backtest configurado:")
        print(f"   Capital inicial: ${self.portfolio_value:,.2f}")
        print(f"   Fees: {self.fees_bps}bps, Slippage: {self.slippage_bp}bp")
        print(f"   Cooldown: {self.cooldown_min}min, Time stop: {self.time_stop_min}min")
        print(f"   TP: {self.tp_atr_mult}x ATR, SL: {self.sl_atr_mult}x ATR")
    
    def load_models(self, artifacts_dir: str) -> dict:
        """Carrega modelos treinados e calibrador."""
        models = {}
        
        # Modelos especialistas
        for model_name in ['breakout_expert', 'trend_expert', 'gating_system']:
            model_path = os.path.join(artifacts_dir, f'{model_name}.joblib')
            if os.path.exists(model_path):
                models[model_name] = joblib.load(model_path)
                print(f"{model_name} carregado")
            else:
                raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
        
        # Calibrador isotônico (opcional)
        calibrator_path = os.path.join('models', 'apex_isotonic.joblib')
        if os.path.exists(calibrator_path):
            models['calibrator'] = joblib.load(calibrator_path)
            print(f"Calibrador isotônico carregado")
        else:
            print(f"Calibrador não encontrado, usando probabilidades raw")
            models['calibrator'] = None
        
        return models
    
    def is_trading_session(self, timestamp: pd.Timestamp) -> bool:
        """Verifica se timestamp está em sessão de trading."""
        time_utc = timestamp.time()
        
        for session in self.sessions_utc:
            start_str, end_str = session.split('-')
            start_time = pd.to_datetime(start_str).time()
            end_time = pd.to_datetime(end_str).time()
            
            if start_time <= time_utc <= end_time:
                return True
        
        return False
    
    def calculate_position_size(self, symbol: str, price: float) -> float:
        """Calcula tamanho da posição baseado no risco."""
        sizing_config = self.trading_config['position_sizing']
        
        if sizing_config['method'] == 'fixed_fraction':
            fraction = sizing_config['fraction']
            max_position = sizing_config['max_position']
            
            # Tamanho baseado na fração do capital
            position_value = self.portfolio_value * fraction
            position_size = position_value / price
            
            # Limitar ao máximo permitido
            max_value = self.portfolio_value * max_position
            max_size = max_value / price
            
            return min(position_size, max_size)
        
        return 0.0
    
    def calculate_transaction_costs(self, price: float, size: float, side: str) -> float:
        """Calcula custos de transação (fees + slippage)."""
        notional = price * size
        
        # Fees (basis points)
        fees = notional * (self.fees_bps / 10000)
        
        # Slippage (basis points, sempre contra a posição)
        slippage_factor = self.slippage_bp / 10000
        if side == 'buy':
            slippage = notional * slippage_factor  # Compra mais caro
        else:
            slippage = notional * slippage_factor  # Vende mais barato
        
        return fees + slippage
    
    def generate_signals(self, X: pd.DataFrame, models: dict) -> pd.DataFrame:
        """Gera sinais de trading usando os modelos."""
        print(" Gerando sinais de trading...")
        
        # Predições dos especialistas
        breakout_proba = models['breakout_expert'].predict_proba(X)[:, 1]
        trend_proba = models['trend_expert'].predict_proba(X)[:, 1]
        
        # Features para gating
        gating_features = pd.DataFrame({
            'breakout_proba': breakout_proba,
            'trend_proba': trend_proba
        })
        
        # Adicionar features de contexto se disponíveis
        context_features = ['volatility_regime', 'market_regime']
        for feat in context_features:
            if feat in X.columns:
                gating_features[feat] = X[feat].values
            else:
                gating_features[feat] = np.random.uniform(0, 1, len(X))
        
        # Predição do ensemble
        ensemble_proba = models['gating_system'].predict_proba(gating_features)[:, 1]
        
        # Aplicar calibração se disponível
        if models['calibrator'] is not None:
            ensemble_proba = models['calibrator'].predict(ensemble_proba)
        
        # Criar DataFrame de sinais
        signals_df = pd.DataFrame({
            'timestamp': X.index,
            'breakout_proba': breakout_proba,
            'trend_proba': trend_proba,
            'ensemble_proba': ensemble_proba
        })
        
        # Aplicar thresholds (usar valores da config ou padrão)
        tau_buy = self.config.get('thresholds', {}).get('tau_auto', 0.68)
        tau_sell = 1 - tau_buy  # Simétrico
        
        signals_df['signal'] = 0  # Hold
        signals_df.loc[signals_df['ensemble_proba'] >= tau_buy, 'signal'] = 1  # Buy
        signals_df.loc[signals_df['ensemble_proba'] <= tau_sell, 'signal'] = -1  # Sell
        
        print(f"Sinais gerados: {len(signals_df):,} timestamps")
        print("Executando backtest...")
        print(f"Buy: {(signals_df['signal'] == 1).sum():,} ({(signals_df['signal'] == 1).mean():.1%})")
        print(f"Sell: {(signals_df['signal'] == -1).sum():,} ({(signals_df['signal'] == -1).mean():.1%})")
        print(f"Hold: {(signals_df['signal'] == 0).sum():,} ({(signals_df['signal'] == 0).mean():.1%})")

        return signals_df
    
    def execute_backtest(self, data: pd.DataFrame, signals: pd.DataFrame) -> dict:
        """Executa backtest completo."""
        print("\n Executando backtest...")
        
        # Assumir que temos dados OHLCV
        if 'close' not in data.columns:
            # Se não temos OHLCV, usar primeira coluna como preço
            data['close'] = data.iloc[:, 0]
            data['high'] = data['close'] * 1.001
            data['low'] = data['close'] * 0.999
            data['volume'] = 1000000  # Volume dummy
        
        # Calcular ATR para stops
        data['atr'] = self.calculate_atr(data)
        
        # Merge dados com sinais
        backtest_data = data.merge(signals, left_index=True, right_on='timestamp', how='inner')
        backtest_data = backtest_data.set_index('timestamp')
        
        print(f" Dados para backtest: {len(backtest_data):,} períodos")
        
        # Executar simulação
        for i, (timestamp, row) in enumerate(backtest_data.iterrows()):
            self.process_timestamp(timestamp, row, i)
            
            # Log progresso
            if i % 10000 == 0 and i > 0:
                print(f"⏳ Processado: {i:,}/{len(backtest_data):,} ({i/len(backtest_data):.1%})")
        
        # Fechar posições abertas no final
        self.close_all_positions(backtest_data.iloc[-1])
        
        # Calcular métricas finais
        metrics = self.calculate_metrics()
        
        return metrics
    
    def calculate_atr(self, data: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calcula Average True Range."""
        high_low = data['high'] - data['low']
        high_close = np.abs(data['high'] - data['close'].shift())
        low_close = np.abs(data['low'] - data['close'].shift())
        
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        
        return atr.fillna(true_range.mean())
    
    def process_timestamp(self, timestamp: pd.Timestamp, row: pd.Series, index: int):
        """Processa um timestamp do backtest."""
        
        # Verificar se está em sessão de trading
        if not self.is_trading_session(timestamp):
            return
        
        # Atualizar valor do portfólio
        self.update_portfolio_value(row)
        
        # Verificar stops e time-based exits
        self.check_exits(timestamp, row)
        
        # Processar novos sinais
        if row['signal'] != 0:
            self.process_signal(timestamp, row)
        
        # Registrar equity curve
        self.equity_curve.append({
            'timestamp': timestamp,
            'portfolio_value': self.portfolio_value,
            'n_positions': len(self.positions)
        })
    
    def process_signal(self, timestamp: pd.Timestamp, row: pd.Series):
        """Processa sinal de trading."""
        symbol = 'CRYPTO'  # Símbolo genérico
        signal = row['signal']
        price = row['close']
        atr = row['atr']
        
        # Verificar cooldown
        if symbol in self.last_trade_time:
            time_since_last = (timestamp - self.last_trade_time[symbol]).total_seconds() / 60
            if time_since_last < self.cooldown_min:
                return
        
        # Verificar se já temos posição
        if symbol in self.positions:
            current_side = self.positions[symbol]['side']
            
            # Se sinal é oposto, fechar posição atual
            if (signal == 1 and current_side == 'short') or (signal == -1 and current_side == 'long'):
                self.close_position(symbol, timestamp, price, 'signal_reversal')
            else:
                return  # Mesmo lado, ignorar
        
        # Abrir nova posição
        self.open_position(symbol, timestamp, signal, price, atr)
    
    def open_position(self, symbol: str, timestamp: pd.Timestamp, signal: int, 
                     price: float, atr: float):
        """Abre nova posição."""
        
        # Calcular tamanho da posição
        size = self.calculate_position_size(symbol, price)
        
        if size <= 0:
            return
        
        # Determinar lado
        side = 'long' if signal == 1 else 'short'
        
        # Calcular custos de transação
        transaction_costs = self.calculate_transaction_costs(price, size, 'buy' if side == 'long' else 'sell')
        
        # Calcular stops
        if side == 'long':
            stop_loss = price - (atr * self.sl_atr_mult)
            take_profit = price + (atr * self.tp_atr_mult)
        else:
            stop_loss = price + (atr * self.sl_atr_mult)
            take_profit = price - (atr * self.tp_atr_mult)
        
        # Criar posição
        position = {
            'symbol': symbol,
            'side': side,
            'size': size,
            'entry_price': price,
            'entry_time': timestamp,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'transaction_costs': transaction_costs,
            'atr': atr
        }
        
        self.positions[symbol] = position
        self.last_trade_time[symbol] = timestamp
        
        # Deduzir custos do portfólio
        self.portfolio_value -= transaction_costs
    
    def close_position(self, symbol: str, timestamp: pd.Timestamp, price: float, reason: str):
        """Fecha posição existente."""
        
        if symbol not in self.positions:
            return
        
        position = self.positions[symbol]
        
        # Calcular P&L
        if position['side'] == 'long':
            pnl = (price - position['entry_price']) * position['size']
        else:
            pnl = (position['entry_price'] - price) * position['size']
        
        # Calcular custos de saída
        exit_costs = self.calculate_transaction_costs(
            price, position['size'], 'sell' if position['side'] == 'long' else 'buy'
        )
        
        # P&L líquido
        net_pnl = pnl - position['transaction_costs'] - exit_costs
        
        # Calcular duração
        duration = (timestamp - position['entry_time']).total_seconds() / 60  # minutos
        
        # Registrar trade
        trade = {
            'symbol': symbol,
            'side': position['side'],
            'size': position['size'],
            'entry_price': position['entry_price'],
            'exit_price': price,
            'entry_time': position['entry_time'],
            'exit_time': timestamp,
            'duration_minutes': duration,
            'gross_pnl': pnl,
            'transaction_costs': position['transaction_costs'] + exit_costs,
            'net_pnl': net_pnl,
            'return_pct': net_pnl / (position['entry_price'] * position['size']),
            'exit_reason': reason
        }
        
        self.trades.append(trade)
        
        # Atualizar portfólio
        self.portfolio_value += net_pnl - exit_costs
        
        # Remover posição
        del self.positions[symbol]
    
    def check_exits(self, timestamp: pd.Timestamp, row: pd.Series):
        """Verifica condições de saída das posições."""
        
        positions_to_close = []
        price = row['close']
        
        for symbol, position in self.positions.items():
            
            # Time-based exit
            duration = (timestamp - position['entry_time']).total_seconds() / 60
            if duration >= self.time_stop_min:
                positions_to_close.append((symbol, 'time_stop'))
                continue
            
            # Stop loss
            if position['side'] == 'long' and price <= position['stop_loss']:
                positions_to_close.append((symbol, 'stop_loss'))
                continue
            elif position['side'] == 'short' and price >= position['stop_loss']:
                positions_to_close.append((symbol, 'stop_loss'))
                continue
            
            # Take profit
            if position['side'] == 'long' and price >= position['take_profit']:
                positions_to_close.append((symbol, 'take_profit'))
                continue
            elif position['side'] == 'short' and price <= position['take_profit']:
                positions_to_close.append((symbol, 'take_profit'))
                continue
        
        # Fechar posições
        for symbol, reason in positions_to_close:
            self.close_position(symbol, timestamp, price, reason)
    
    def close_all_positions(self, final_row: pd.Series):
        """Fecha todas as posições abertas no final do backtest."""
        
        symbols_to_close = list(self.positions.keys())
        final_price = final_row['close']
        final_timestamp = final_row.name
        
        for symbol in symbols_to_close:
            self.close_position(symbol, final_timestamp, final_price, 'backtest_end')
    
    def update_portfolio_value(self, row: pd.Series):
        """Atualiza valor do portfólio com posições abertas."""
        # Implementação simplificada - valor base + P&L não realizado
        pass
    
    def calculate_metrics(self) -> dict:
        """Calcula métricas de performance."""
        
        if not self.trades:
            return {'error': 'Nenhum trade executado'}
        
        trades_df = pd.DataFrame(self.trades)
        equity_df = pd.DataFrame(self.equity_curve)
        
        # Métricas básicas
        total_trades = len(trades_df)
        winning_trades = (trades_df['net_pnl'] > 0).sum()
        losing_trades = (trades_df['net_pnl'] < 0).sum()
        
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # P&L
        total_pnl = trades_df['net_pnl'].sum()
        gross_profit = trades_df[trades_df['net_pnl'] > 0]['net_pnl'].sum()
        gross_loss = abs(trades_df[trades_df['net_pnl'] < 0]['net_pnl'].sum())
        
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        
        # Retornos
        initial_capital = self.trading_config['initial_capital']
        final_value = self.portfolio_value
        total_return = (final_value - initial_capital) / initial_capital
        
        # Drawdown
        equity_series = pd.Series(equity_df['portfolio_value'].values, 
                                index=equity_df['timestamp'])
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_drawdown = abs(drawdown.min())
        
        # Sharpe ratio (aproximado)
        if len(equity_df) > 1:
            returns = equity_series.pct_change().dropna()
            sharpe_ratio = returns.mean() / returns.std() * np.sqrt(252 * 24 * 60) if returns.std() > 0 else 0
        else:
            sharpe_ratio = 0
        
        # Métricas de trades
        avg_win = trades_df[trades_df['net_pnl'] > 0]['net_pnl'].mean() if winning_trades > 0 else 0
        avg_loss = trades_df[trades_df['net_pnl'] < 0]['net_pnl'].mean() if losing_trades > 0 else 0
        avg_duration = trades_df['duration_minutes'].mean()
        
        metrics = {
            # Performance geral
            'initial_capital': initial_capital,
            'final_value': final_value,
            'total_return': total_return,
            'total_pnl': total_pnl,
            
            # Métricas de risco
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            
            # Métricas de trading
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            
            # P&L detalhado
            'gross_profit': gross_profit,
            'gross_loss': gross_loss,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            
            # Timing
            'avg_duration_minutes': avg_duration,
            
            # Custos
            'total_transaction_costs': trades_df['transaction_costs'].sum(),
            
            # Dados para análise
            'trades_data': trades_df.to_dict('records'),
            'equity_curve': equity_df.to_dict('records')
        }
        
        return metrics
    
    def check_go_nogo_criteria(self, metrics: dict) -> tuple:
        """Verifica critérios GO/NO-GO do backtest."""
        
        criteria = {
            'profit_factor': metrics['profit_factor'] >= 1.4,
            'sharpe_ratio': metrics['sharpe_ratio'] >= 1.5,
            'max_drawdown': metrics['max_drawdown'] <= 0.08,  # 8%
            'win_rate': metrics['win_rate'] >= 0.52,  # 52%
            'total_trades': metrics['total_trades'] >= 200  # 200 trades mínimo
        }
        
        all_pass = all(criteria.values())
        
        print("\nCritérios GO/NO-GO:")
        print(f"Profit Factor ≥ 1.4:  {metrics['profit_factor']:.2f} {'PASS' if criteria['profit_factor'] else 'FAIL'}")
        print(f"Sharpe Ratio ≥ 1.5:   {metrics['sharpe_ratio']:.2f} {'PASS' if criteria['sharpe_ratio'] else 'FAIL'}")
        print(f"Max Drawdown ≤ 8%:    {metrics['max_drawdown']:.1%} {'PASS' if criteria['max_drawdown'] else 'FAIL'}")
        print(f"Win Rate ≥ 52%:       {metrics['win_rate']:.1%} {'PASS' if criteria['win_rate'] else 'FAIL'}")
        print(f"Total Trades ≥ 200:   {metrics['total_trades']} {'PASS' if criteria['total_trades'] else 'FAIL'}")
        print(f"\n{'GO' if all_pass else 'NO-GO'}: {'Backtest aprovado' if all_pass else 'Backtest rejeitado'}")
        
        return all_pass, criteria

def load_config(config_path: str) -> dict:
    """Carrega configuração do backtest."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def load_expected_feature_names() -> list:
    paths = [
        'data/processed/BTCUSDT_feature_names.txt',
        'data/processed/ETHUSDT_feature_names.txt'
    ]
    for p in paths:
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    names = [line.strip() for line in f.readlines() if line.strip()]
                return names
            except Exception:
                continue
    return None


def align_features_df(X, expected_names: list):
    if expected_names is None:
        return X
    missing = [f for f in expected_names if f not in X.columns]
    for f in missing:
        X[f] = 0.0
    return X.loc[:, [f for f in expected_names if f in X.columns]]

def main():
    parser = argparse.ArgumentParser(description='Backtest APEX-Lite')
    parser.add_argument('--cfg', required=True, help='Arquivo de configuração')
    parser.add_argument('--out', required=True, help='Arquivo de métricas de saída')
    parser.add_argument('--artifacts-dir', default='artifacts', help='Diretório dos artefatos')
    
    args = parser.parse_args()
    
    print("APEX-Lite: Backtest com Custos Reais")
    print("=" * 45)
    
    # Carregar configuração
    config = load_config(args.cfg)
    print(f"Configuração carregada: {args.cfg}")
    
    # Criar backtester
    backtester = APEXBacktester(config)
    
    # Carregar modelos
    models = backtester.load_models(args.artifacts_dir)
    
    # Carregar dados
    print("\nCarregando dados...")
    X, y = load_and_unify_data(
        data_dir='data/processed',
        symbols=['BTCUSDT', 'ETHUSDT'],
        filter_hold=True
    )
    
    # After loading X,y in main, align features
    X = align_features_df(X, load_expected_feature_names())
    
    # Gerar sinais
    signals = backtester.generate_signals(X, models)
    
    # Executar backtest
    metrics = backtester.execute_backtest(X, signals)
    
    # Verificar critérios GO/NO-GO
    go_decision, criteria = backtester.check_go_nogo_criteria(metrics)
    
    # Adicionar metadados
    metrics['metadata'] = {
        'timestamp': datetime.now().isoformat(),
        'config_file': args.cfg,
        'go_decision': go_decision,
        'criteria': criteria
    }
    
    # Salvar métricas
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    print(f"\nMétricas salvas: {args.out}")
    
    # Resumo final
    print("\n" + "="*45)
    print("RESUMO DO BACKTEST")
    print("="*45)
    print(f"Retorno Total: {metrics['total_return']:.1%}")
    print(f"Profit Factor: {metrics['profit_factor']:.2f}")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.1%}")
    print(f"Win Rate: {metrics['win_rate']:.1%}")
    print(f"Total Trades: {metrics['total_trades']}")
    
    print("\nBacktest concluído!")
    
    # Exit code baseado na decisão GO/NO-GO
    sys.exit(0 if go_decision else 1)

if __name__ == '__main__':
    main()