"""Performance metrics calculation for APEX-Lite backtest"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
import warnings

from ..utils import setup_logger


class PerformanceMetrics:
    """Calculate comprehensive performance metrics for backtest results"""
    
    def __init__(self, trades: List, equity_curve: List[Tuple[datetime, float]]):
        self.trades = trades
        self.equity_curve = equity_curve
        self.logger = setup_logger(f"{__name__}.PerformanceMetrics")
        
        # Convert to DataFrames for easier analysis
        self.trades_df = self._trades_to_dataframe()
        self.equity_df = self._equity_to_dataframe()
        self.returns_series = self._calculate_returns()
    
    def _trades_to_dataframe(self) -> pd.DataFrame:
        """Convert trades list to DataFrame"""
        if not self.trades:
            return pd.DataFrame()
        
        trade_data = []
        for trade in self.trades:
            if trade.pnl is not None:  # Only closed trades
                trade_data.append({
                    'entry_time': trade.entry_time,
                    'exit_time': trade.exit_time,
                    'symbol': trade.symbol,
                    'side': trade.side,
                    'entry_price': trade.entry_price,
                    'exit_price': trade.exit_price,
                    'size': trade.size,
                    'pnl': trade.pnl,
                    'pnl_pct': trade.pnl / (trade.size * trade.entry_price) if trade.size * trade.entry_price != 0 else 0,
                    'duration_hours': trade.duration_hours,
                    'confidence': trade.signal_confidence,
                    'exit_reason': trade.exit_reason,
                    'commission': trade.commission,
                    'slippage': trade.slippage
                })
        
        if not trade_data:
            return pd.DataFrame()
        
        df = pd.DataFrame(trade_data)
        df['entry_time'] = pd.to_datetime(df['entry_time'])
        df['exit_time'] = pd.to_datetime(df['exit_time'])
        
        return df
    
    def _equity_to_dataframe(self) -> pd.DataFrame:
        """Convert equity curve to DataFrame"""
        if not self.equity_curve:
            return pd.DataFrame()
        
        timestamps, values = zip(*self.equity_curve)
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(timestamps),
            'portfolio_value': values
        })
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def _calculate_returns(self) -> pd.Series:
        """Calculate portfolio returns from equity curve"""
        if self.equity_df.empty:
            return pd.Series()
        
        returns = self.equity_df['portfolio_value'].pct_change().dropna()
        return returns
    
    def calculate_all_metrics(self) -> Dict[str, Any]:
        """Calculate all performance metrics"""
        metrics = {
            'basic_metrics': self.calculate_basic_metrics(),
            'risk_metrics': self.calculate_risk_metrics(),
            'trade_metrics': self.calculate_trade_metrics(),
            'drawdown_metrics': self.calculate_drawdown_metrics(),
            'ratio_metrics': self.calculate_ratio_metrics(),
            'time_metrics': self.calculate_time_metrics()
        }
        
        return metrics
    
    def calculate_basic_metrics(self) -> Dict[str, float]:
        """Calculate basic performance metrics"""
        if self.equity_df.empty:
            return {}
        
        initial_value = self.equity_df['portfolio_value'].iloc[0]
        final_value = self.equity_df['portfolio_value'].iloc[-1]
        
        # Calculate time period
        start_date = self.equity_df.index[0]
        end_date = self.equity_df.index[-1]
        days = (end_date - start_date).days
        years = days / 365.25
        
        total_return = (final_value - initial_value) / initial_value
        annualized_return = (final_value / initial_value) ** (1 / years) - 1 if years > 0 else 0
        
        metrics = {
            'initial_capital': float(initial_value),
            'final_value': float(final_value),
            'total_return': float(total_return),
            'total_return_pct': float(total_return * 100),
            'annualized_return': float(annualized_return),
            'annualized_return_pct': float(annualized_return * 100),
            'trading_days': int(days),
            'trading_years': float(years)
        }
        
        return metrics
    
    def calculate_risk_metrics(self) -> Dict[str, float]:
        """Calculate risk-related metrics"""
        if self.returns_series.empty:
            return {}
        
        # Volatility metrics
        daily_vol = self.returns_series.std()
        annualized_vol = daily_vol * np.sqrt(252)  # Assuming daily returns
        
        # Downside deviation
        negative_returns = self.returns_series[self.returns_series < 0]
        downside_deviation = negative_returns.std() if len(negative_returns) > 0 else 0
        annualized_downside_dev = downside_deviation * np.sqrt(252)
        
        # Value at Risk (VaR)
        var_95 = self.returns_series.quantile(0.05) if len(self.returns_series) > 0 else 0
        var_99 = self.returns_series.quantile(0.01) if len(self.returns_series) > 0 else 0
        
        # Conditional Value at Risk (CVaR)
        cvar_95 = self.returns_series[self.returns_series <= var_95].mean() if len(self.returns_series[self.returns_series <= var_95]) > 0 else 0
        cvar_99 = self.returns_series[self.returns_series <= var_99].mean() if len(self.returns_series[self.returns_series <= var_99]) > 0 else 0
        
        metrics = {
            'volatility_daily': float(daily_vol),
            'volatility_annualized': float(annualized_vol),
            'downside_deviation_daily': float(downside_deviation),
            'downside_deviation_annualized': float(annualized_downside_dev),
            'var_95_daily': float(var_95),
            'var_99_daily': float(var_99),
            'cvar_95_daily': float(cvar_95),
            'cvar_99_daily': float(cvar_99)
        }
        
        return metrics
    
    def calculate_trade_metrics(self) -> Dict[str, Any]:
        """Calculate trade-specific metrics"""
        if self.trades_df.empty:
            return {}
        
        total_trades = len(self.trades_df)
        winning_trades = len(self.trades_df[self.trades_df['pnl'] > 0])
        losing_trades = len(self.trades_df[self.trades_df['pnl'] < 0])
        
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # PnL statistics
        avg_win = self.trades_df[self.trades_df['pnl'] > 0]['pnl'].mean() if winning_trades > 0 else 0
        avg_loss = self.trades_df[self.trades_df['pnl'] < 0]['pnl'].mean() if losing_trades > 0 else 0
        
        profit_factor = abs(avg_win * winning_trades / (avg_loss * losing_trades)) if losing_trades > 0 and avg_loss != 0 else float('inf')
        
        # Largest wins/losses
        largest_win = self.trades_df['pnl'].max() if total_trades > 0 else 0
        largest_loss = self.trades_df['pnl'].min() if total_trades > 0 else 0
        
        # Trade duration
        avg_duration = self.trades_df['duration_hours'].mean() if total_trades > 0 else 0
        
        # Consecutive wins/losses
        consecutive_wins, consecutive_losses = self._calculate_consecutive_trades()
        
        # Exit reason analysis
        exit_reasons = self.trades_df['exit_reason'].value_counts().to_dict() if total_trades > 0 else {}
        
        metrics = {
            'total_trades': int(total_trades),
            'winning_trades': int(winning_trades),
            'losing_trades': int(losing_trades),
            'win_rate': float(win_rate),
            'win_rate_pct': float(win_rate * 100),
            'average_win': float(avg_win),
            'average_loss': float(avg_loss),
            'profit_factor': float(profit_factor),
            'largest_win': float(largest_win),
            'largest_loss': float(largest_loss),
            'average_duration_hours': float(avg_duration),
            'max_consecutive_wins': int(consecutive_wins),
            'max_consecutive_losses': int(consecutive_losses),
            'exit_reasons': exit_reasons
        }
        
        return metrics
    
    def _calculate_consecutive_trades(self) -> Tuple[int, int]:
        """Calculate maximum consecutive wins and losses"""
        if self.trades_df.empty:
            return 0, 0
        
        # Create win/loss sequence
        wins = (self.trades_df['pnl'] > 0).astype(int)
        losses = (self.trades_df['pnl'] < 0).astype(int)
        
        # Calculate consecutive sequences
        max_consecutive_wins = self._max_consecutive(wins)
        max_consecutive_losses = self._max_consecutive(losses)
        
        return max_consecutive_wins, max_consecutive_losses
    
    def _max_consecutive(self, series: pd.Series) -> int:
        """Calculate maximum consecutive 1s in a binary series"""
        if series.empty:
            return 0
        
        max_count = 0
        current_count = 0
        
        for value in series:
            if value == 1:
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0
        
        return max_count
    
    def calculate_drawdown_metrics(self) -> Dict[str, float]:
        """Calculate drawdown-related metrics"""
        if self.equity_df.empty:
            return {}
        
        # Calculate running maximum (peak)
        equity_values = self.equity_df['portfolio_value']
        running_max = equity_values.expanding().max()
        
        # Calculate drawdown
        drawdown = (equity_values - running_max) / running_max
        drawdown_pct = drawdown * 100
        
        # Maximum drawdown
        max_drawdown = drawdown.min()
        max_drawdown_pct = max_drawdown * 100
        
        # Average drawdown
        negative_drawdowns = drawdown[drawdown < 0]
        avg_drawdown = negative_drawdowns.mean() if len(negative_drawdowns) > 0 else 0
        avg_drawdown_pct = avg_drawdown * 100
        
        # Drawdown duration
        drawdown_periods = self._calculate_drawdown_periods(drawdown)
        max_drawdown_duration = max(drawdown_periods) if drawdown_periods else 0
        avg_drawdown_duration = np.mean(drawdown_periods) if drawdown_periods else 0
        
        # Recovery factor
        total_return = (equity_values.iloc[-1] - equity_values.iloc[0]) / equity_values.iloc[0]
        recovery_factor = total_return / abs(max_drawdown) if max_drawdown != 0 else float('inf')
        
        metrics = {
            'max_drawdown': float(max_drawdown),
            'max_drawdown_pct': float(max_drawdown_pct),
            'average_drawdown': float(avg_drawdown),
            'average_drawdown_pct': float(avg_drawdown_pct),
            'max_drawdown_duration_days': int(max_drawdown_duration),
            'average_drawdown_duration_days': float(avg_drawdown_duration),
            'recovery_factor': float(recovery_factor)
        }
        
        return metrics
    
    def _calculate_drawdown_periods(self, drawdown: pd.Series) -> List[int]:
        """Calculate drawdown periods in days"""
        periods = []
        in_drawdown = False
        start_date = None
        
        for date, dd in drawdown.items():
            if dd < 0 and not in_drawdown:
                # Start of drawdown
                in_drawdown = True
                start_date = date
            elif dd >= 0 and in_drawdown:
                # End of drawdown
                in_drawdown = False
                if start_date is not None:
                    duration = (date - start_date).days
                    periods.append(duration)
        
        # Handle case where we end in drawdown
        if in_drawdown and start_date is not None:
            duration = (drawdown.index[-1] - start_date).days
            periods.append(duration)
        
        return periods
    
    def calculate_ratio_metrics(self) -> Dict[str, float]:
        """Calculate various performance ratios"""
        basic_metrics = self.calculate_basic_metrics()
        risk_metrics = self.calculate_risk_metrics()
        drawdown_metrics = self.calculate_drawdown_metrics()
        
        if not basic_metrics or not risk_metrics:
            return {}
        
        annualized_return = basic_metrics.get('annualized_return', 0)
        volatility = risk_metrics.get('volatility_annualized', 1)
        downside_dev = risk_metrics.get('downside_deviation_annualized', 1)
        max_drawdown = abs(drawdown_metrics.get('max_drawdown', 1))
        
        # Sharpe Ratio (assuming 0% risk-free rate)
        sharpe_ratio = annualized_return / volatility if volatility != 0 else 0
        
        # Sortino Ratio
        sortino_ratio = annualized_return / downside_dev if downside_dev != 0 else 0
        
        # Calmar Ratio
        calmar_ratio = annualized_return / max_drawdown if max_drawdown != 0 else 0
        
        # Information Ratio (simplified, assuming benchmark return = 0)
        tracking_error = volatility  # Simplified
        information_ratio = annualized_return / tracking_error if tracking_error != 0 else 0
        
        metrics = {
            'sharpe_ratio': float(sharpe_ratio),
            'sortino_ratio': float(sortino_ratio),
            'calmar_ratio': float(calmar_ratio),
            'information_ratio': float(information_ratio)
        }
        
        return metrics
    
    def calculate_time_metrics(self) -> Dict[str, Any]:
        """Calculate time-based performance metrics"""
        if self.equity_df.empty or self.returns_series.empty:
            return {}
        
        # Monthly returns
        monthly_returns = self.returns_series.resample('M').apply(lambda x: (1 + x).prod() - 1)
        
        # Best and worst months
        best_month = monthly_returns.max() if len(monthly_returns) > 0 else 0
        worst_month = monthly_returns.min() if len(monthly_returns) > 0 else 0
        
        # Positive months percentage
        positive_months = len(monthly_returns[monthly_returns > 0])
        total_months = len(monthly_returns)
        positive_months_pct = positive_months / total_months * 100 if total_months > 0 else 0
        
        # Weekly returns
        weekly_returns = self.returns_series.resample('W').apply(lambda x: (1 + x).prod() - 1)
        best_week = weekly_returns.max() if len(weekly_returns) > 0 else 0
        worst_week = weekly_returns.min() if len(weekly_returns) > 0 else 0
        
        metrics = {
            'best_month': float(best_month),
            'best_month_pct': float(best_month * 100),
            'worst_month': float(worst_month),
            'worst_month_pct': float(worst_month * 100),
            'positive_months': int(positive_months),
            'total_months': int(total_months),
            'positive_months_pct': float(positive_months_pct),
            'best_week': float(best_week),
            'best_week_pct': float(best_week * 100),
            'worst_week': float(worst_week),
            'worst_week_pct': float(worst_week * 100)
        }
        
        return metrics
    
    def get_monthly_returns_table(self) -> pd.DataFrame:
        """Get monthly returns table"""
        if self.returns_series.empty:
            return pd.DataFrame()
        
        # Calculate monthly returns
        monthly_returns = self.returns_series.resample('M').apply(lambda x: (1 + x).prod() - 1)
        
        # Create pivot table by year and month
        monthly_returns.index = pd.to_datetime(monthly_returns.index)
        monthly_df = pd.DataFrame({
            'Year': monthly_returns.index.year,
            'Month': monthly_returns.index.month,
            'Return': monthly_returns.values
        })
        
        # Pivot to create year x month table
        pivot_table = monthly_df.pivot(index='Year', columns='Month', values='Return')
        
        # Add month names as columns
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        pivot_table.columns = [month_names[i-1] for i in pivot_table.columns]
        
        # Add yearly totals
        pivot_table['Year Total'] = (1 + pivot_table.fillna(0)).prod(axis=1) - 1
        
        return pivot_table
    
    def print_summary(self):
        """Print a summary of key performance metrics"""
        metrics = self.calculate_all_metrics()
        
        print("\n" + "="*50)
        print("APEX-LITE BACKTEST PERFORMANCE SUMMARY")
        print("="*50)
        
        # Basic metrics
        basic = metrics.get('basic_metrics', {})
        if basic:
            print(f"\nBasic Performance:")
            print(f"  Total Return: {basic.get('total_return_pct', 0):.2f}%")
            print(f"  Annualized Return: {basic.get('annualized_return_pct', 0):.2f}%")
            print(f"  Trading Period: {basic.get('trading_days', 0)} days ({basic.get('trading_years', 0):.2f} years)")
        
        # Risk metrics
        risk = metrics.get('risk_metrics', {})
        if risk:
            print(f"\nRisk Metrics:")
            print(f"  Annualized Volatility: {risk.get('volatility_annualized', 0)*100:.2f}%")
            print(f"  Daily VaR (95%): {risk.get('var_95_daily', 0)*100:.2f}%")
        
        # Drawdown metrics
        drawdown = metrics.get('drawdown_metrics', {})
        if drawdown:
            print(f"\nDrawdown Metrics:")
            print(f"  Maximum Drawdown: {drawdown.get('max_drawdown_pct', 0):.2f}%")
            print(f"  Average Drawdown: {drawdown.get('average_drawdown_pct', 0):.2f}%")
            print(f"  Max Drawdown Duration: {drawdown.get('max_drawdown_duration_days', 0)} days")
        
        # Ratio metrics
        ratios = metrics.get('ratio_metrics', {})
        if ratios:
            print(f"\nPerformance Ratios:")
            print(f"  Sharpe Ratio: {ratios.get('sharpe_ratio', 0):.3f}")
            print(f"  Sortino Ratio: {ratios.get('sortino_ratio', 0):.3f}")
            print(f"  Calmar Ratio: {ratios.get('calmar_ratio', 0):.3f}")
        
        # Trade metrics
        trades = metrics.get('trade_metrics', {})
        if trades:
            print(f"\nTrade Statistics:")
            print(f"  Total Trades: {trades.get('total_trades', 0)}")
            print(f"  Win Rate: {trades.get('win_rate_pct', 0):.2f}%")
            print(f"  Profit Factor: {trades.get('profit_factor', 0):.2f}")
            print(f"  Average Win: ${trades.get('average_win', 0):.2f}")
            print(f"  Average Loss: ${trades.get('average_loss', 0):.2f}")
            print(f"  Max Consecutive Wins: {trades.get('max_consecutive_wins', 0)}")
            print(f"  Max Consecutive Losses: {trades.get('max_consecutive_losses', 0)}")
        
        print("\n" + "="*50)