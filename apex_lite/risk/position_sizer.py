"""Position sizing system for APEX-Lite"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from dataclasses import dataclass
from enum import Enum

from ..utils import setup_logger, Config


class SizingMethod(Enum):
    """Position sizing methods"""
    FIXED_RISK = "fixed_risk"
    KELLY = "kelly"
    VOLATILITY_TARGET = "volatility_target"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    ADAPTIVE = "adaptive"


@dataclass
class SizingInput:
    """Input data for position sizing"""
    symbol: str
    signal_confidence: float
    predicted_return: float
    volatility: float
    current_price: float
    portfolio_value: float
    portfolio_volatility: float
    correlation_with_portfolio: float
    recent_performance: List[float]  # Recent trade returns
    market_regime: str  # 'trending', 'ranging', 'volatile'


@dataclass
class SizingOutput:
    """Output from position sizing"""
    position_size: float  # As fraction of portfolio
    position_value: float  # Dollar value
    risk_amount: float  # Amount at risk
    expected_return: float
    risk_reward_ratio: float
    confidence_adjustment: float
    volatility_adjustment: float
    correlation_adjustment: float
    final_adjustment: float
    method_used: SizingMethod
    metadata: Dict[str, Any]


class PositionSizer:
    """Advanced position sizing system"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(f"{__name__}.PositionSizer")
        
        # Sizing parameters
        self.base_risk_per_trade = config.risk.base_risk_per_trade
        self.max_position_size = config.risk.max_position_size
        self.min_position_size = getattr(config.risk, 'min_position_size', 0.001)
        
        # Kelly parameters
        self.kelly_fraction = getattr(config.risk, 'kelly_fraction', 0.25)  # Use 25% of full Kelly
        self.kelly_lookback = getattr(config.risk, 'kelly_lookback', 50)  # Trades for Kelly calculation
        
        # Volatility targeting
        self.target_volatility = getattr(config.risk, 'target_volatility', 0.15)  # 15% annual
        
        # Adaptive parameters
        self.performance_lookback = getattr(config.risk, 'performance_lookback', 20)
        self.adaptation_speed = getattr(config.risk, 'adaptation_speed', 0.1)
        
        # Historical performance tracking
        self.trade_history: List[Dict[str, Any]] = []
        self.current_sizing_method = SizingMethod.ADAPTIVE
        
        # Risk adjustments
        self.risk_multiplier = 1.0
        self.correlation_penalty = getattr(config.risk, 'correlation_penalty', 0.5)
    
    def calculate_position_size(self, sizing_input: SizingInput, 
                              method: Optional[SizingMethod] = None) -> SizingOutput:
        """Calculate optimal position size
        
        Args:
            sizing_input: Input data for sizing calculation
            method: Sizing method to use (if None, uses adaptive)
        
        Returns:
            Position sizing output
        """
        if method is None:
            method = self._select_optimal_method(sizing_input)
        
        # Calculate base position size using selected method
        if method == SizingMethod.FIXED_RISK:
            base_size = self._fixed_risk_sizing(sizing_input)
        elif method == SizingMethod.KELLY:
            base_size = self._kelly_sizing(sizing_input)
        elif method == SizingMethod.VOLATILITY_TARGET:
            base_size = self._volatility_target_sizing(sizing_input)
        elif method == SizingMethod.CONFIDENCE_WEIGHTED:
            base_size = self._confidence_weighted_sizing(sizing_input)
        else:  # ADAPTIVE
            base_size = self._adaptive_sizing(sizing_input)
        
        # Apply adjustments
        adjustments = self._calculate_adjustments(sizing_input)
        
        # Final position size
        final_size = base_size * adjustments['final_multiplier']
        final_size = np.clip(final_size, self.min_position_size, self.max_position_size)
        
        # Calculate output metrics
        position_value = final_size * sizing_input.portfolio_value
        risk_amount = self._calculate_risk_amount(final_size, sizing_input)
        expected_return = final_size * sizing_input.predicted_return
        risk_reward_ratio = abs(expected_return / risk_amount) if risk_amount > 0 else 0
        
        output = SizingOutput(
            position_size=final_size,
            position_value=position_value,
            risk_amount=risk_amount,
            expected_return=expected_return,
            risk_reward_ratio=risk_reward_ratio,
            confidence_adjustment=adjustments['confidence'],
            volatility_adjustment=adjustments['volatility'],
            correlation_adjustment=adjustments['correlation'],
            final_adjustment=adjustments['final_multiplier'],
            method_used=method,
            metadata={
                'base_size': base_size,
                'risk_multiplier': self.risk_multiplier,
                'market_regime': sizing_input.market_regime,
                'signal_strength': sizing_input.signal_confidence
            }
        )
        
        self.logger.debug(f"Position size calculated: {final_size:.4f} for {sizing_input.symbol} using {method.value}")
        
        return output
    
    def _fixed_risk_sizing(self, sizing_input: SizingInput) -> float:
        """Fixed risk per trade sizing
        
        Args:
            sizing_input: Sizing input data
        
        Returns:
            Position size as fraction of portfolio
        """
        # Simple fixed risk approach
        # Risk = position_size * stop_loss_pct
        # position_size = risk / stop_loss_pct
        
        stop_loss_pct = 0.02  # 2% stop loss
        risk_per_trade = self.base_risk_per_trade
        
        position_size = risk_per_trade / stop_loss_pct
        
        return position_size
    
    def _kelly_sizing(self, sizing_input: SizingInput) -> float:
        """Kelly criterion sizing
        
        Args:
            sizing_input: Sizing input data
        
        Returns:
            Position size as fraction of portfolio
        """
        if len(sizing_input.recent_performance) < 10:
            # Fall back to fixed risk if insufficient data
            return self._fixed_risk_sizing(sizing_input)
        
        returns = np.array(sizing_input.recent_performance)
        
        # Calculate Kelly fraction
        # f = (bp - q) / b
        # where b = odds received, p = probability of win, q = probability of loss
        
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        
        if len(wins) == 0 or len(losses) == 0:
            return self._fixed_risk_sizing(sizing_input)
        
        win_rate = len(wins) / len(returns)
        loss_rate = 1 - win_rate
        
        avg_win = np.mean(wins)
        avg_loss = abs(np.mean(losses))
        
        if avg_loss == 0:
            return self._fixed_risk_sizing(sizing_input)
        
        # Kelly fraction
        kelly_f = (win_rate * avg_win - loss_rate * avg_loss) / avg_loss
        
        # Apply Kelly fraction (use partial Kelly for safety)
        kelly_size = kelly_f * self.kelly_fraction
        
        # Ensure positive and reasonable
        kelly_size = max(kelly_size, 0)
        
        return kelly_size
    
    def _volatility_target_sizing(self, sizing_input: SizingInput) -> float:
        """Volatility targeting sizing
        
        Args:
            sizing_input: Sizing input data
        
        Returns:
            Position size as fraction of portfolio
        """
        if sizing_input.volatility <= 0:
            return self._fixed_risk_sizing(sizing_input)
        
        # Target portfolio volatility contribution
        target_contribution = self.target_volatility * 0.3  # 30% of target vol per position
        
        # Position size = target_vol / asset_vol
        position_size = target_contribution / sizing_input.volatility
        
        return position_size
    
    def _confidence_weighted_sizing(self, sizing_input: SizingInput) -> float:
        """Confidence-weighted sizing
        
        Args:
            sizing_input: Sizing input data
        
        Returns:
            Position size as fraction of portfolio
        """
        # Base size from fixed risk
        base_size = self._fixed_risk_sizing(sizing_input)
        
        # Scale by confidence
        confidence_multiplier = sizing_input.signal_confidence ** 2  # Quadratic scaling
        
        return base_size * confidence_multiplier
    
    def _adaptive_sizing(self, sizing_input: SizingInput) -> float:
        """Adaptive sizing combining multiple methods
        
        Args:
            sizing_input: Sizing input data
        
        Returns:
            Position size as fraction of portfolio
        """
        # Calculate sizes using different methods
        fixed_size = self._fixed_risk_sizing(sizing_input)
        kelly_size = self._kelly_sizing(sizing_input)
        vol_size = self._volatility_target_sizing(sizing_input)
        conf_size = self._confidence_weighted_sizing(sizing_input)
        
        # Weight methods based on recent performance
        method_weights = self._get_method_weights()
        
        # Weighted average
        adaptive_size = (
            method_weights['fixed'] * fixed_size +
            method_weights['kelly'] * kelly_size +
            method_weights['volatility'] * vol_size +
            method_weights['confidence'] * conf_size
        )
        
        return adaptive_size
    
    def _calculate_adjustments(self, sizing_input: SizingInput) -> Dict[str, float]:
        """Calculate various adjustments to position size
        
        Args:
            sizing_input: Sizing input data
        
        Returns:
            Dictionary of adjustment factors
        """
        adjustments = {}
        
        # Confidence adjustment
        # Higher confidence = larger position, but with diminishing returns
        conf_adj = 0.5 + 0.5 * sizing_input.signal_confidence ** 0.5
        adjustments['confidence'] = conf_adj
        
        # Volatility adjustment
        # Higher volatility = smaller position
        vol_adj = 1.0 / (1.0 + sizing_input.volatility * 5)
        adjustments['volatility'] = vol_adj
        
        # Correlation adjustment
        # Higher correlation with portfolio = smaller position
        corr_adj = 1.0 - abs(sizing_input.correlation_with_portfolio) * self.correlation_penalty
        adjustments['correlation'] = max(corr_adj, 0.1)  # Minimum 10%
        
        # Market regime adjustment
        regime_adj = self._get_regime_adjustment(sizing_input.market_regime)
        adjustments['regime'] = regime_adj
        
        # Recent performance adjustment
        perf_adj = self._get_performance_adjustment(sizing_input.recent_performance)
        adjustments['performance'] = perf_adj
        
        # Risk multiplier (from risk manager)
        adjustments['risk_multiplier'] = self.risk_multiplier
        
        # Final multiplier
        final_multiplier = (
            adjustments['confidence'] *
            adjustments['volatility'] *
            adjustments['correlation'] *
            adjustments['regime'] *
            adjustments['performance'] *
            adjustments['risk_multiplier']
        )
        
        adjustments['final_multiplier'] = final_multiplier
        
        return adjustments
    
    def _get_regime_adjustment(self, market_regime: str) -> float:
        """Get adjustment factor based on market regime
        
        Args:
            market_regime: Current market regime
        
        Returns:
            Adjustment factor
        """
        regime_adjustments = {
            'trending': 1.2,  # Increase size in trending markets
            'ranging': 0.8,   # Reduce size in ranging markets
            'volatile': 0.6,  # Significantly reduce in volatile markets
            'unknown': 1.0
        }
        
        return regime_adjustments.get(market_regime, 1.0)
    
    def _get_performance_adjustment(self, recent_performance: List[float]) -> float:
        """Get adjustment based on recent performance
        
        Args:
            recent_performance: List of recent trade returns
        
        Returns:
            Performance adjustment factor
        """
        if len(recent_performance) < 5:
            return 1.0
        
        # Take last N trades
        recent_trades = recent_performance[-self.performance_lookback:]
        
        # Calculate win rate and average return
        win_rate = sum(1 for r in recent_trades if r > 0) / len(recent_trades)
        avg_return = np.mean(recent_trades)
        
        # Adjustment based on recent success
        # Good performance = slight increase, poor performance = decrease
        if win_rate > 0.6 and avg_return > 0:
            return min(1.3, 1.0 + avg_return * 2)  # Cap at 30% increase
        elif win_rate < 0.4 or avg_return < -0.02:
            return max(0.5, 1.0 + avg_return * 3)  # Floor at 50% of normal size
        else:
            return 1.0
    
    def _get_method_weights(self) -> Dict[str, float]:
        """Get weights for different sizing methods in adaptive approach
        
        Returns:
            Dictionary of method weights
        """
        # Default equal weights
        weights = {
            'fixed': 0.25,
            'kelly': 0.25,
            'volatility': 0.25,
            'confidence': 0.25
        }
        
        # Adjust weights based on recent performance of each method
        # This would require tracking method-specific performance
        # For now, use static weights
        
        return weights
    
    def _select_optimal_method(self, sizing_input: SizingInput) -> SizingMethod:
        """Select optimal sizing method based on current conditions
        
        Args:
            sizing_input: Sizing input data
        
        Returns:
            Optimal sizing method
        """
        # Simple heuristics for method selection
        
        # Use Kelly if we have sufficient trade history
        if len(sizing_input.recent_performance) >= self.kelly_lookback:
            recent_sharpe = self._calculate_sharpe(sizing_input.recent_performance)
            if recent_sharpe > 1.0:  # Good recent performance
                return SizingMethod.KELLY
        
        # Use volatility targeting in volatile markets
        if sizing_input.market_regime == 'volatile':
            return SizingMethod.VOLATILITY_TARGET
        
        # Use confidence weighting for high-confidence signals
        if sizing_input.signal_confidence > 0.8:
            return SizingMethod.CONFIDENCE_WEIGHTED
        
        # Default to adaptive
        return SizingMethod.ADAPTIVE
    
    def _calculate_risk_amount(self, position_size: float, sizing_input: SizingInput) -> float:
        """Calculate amount at risk for the position
        
        Args:
            position_size: Position size as fraction of portfolio
            sizing_input: Sizing input data
        
        Returns:
            Dollar amount at risk
        """
        # Assume 2% stop loss for risk calculation
        stop_loss_pct = 0.02
        position_value = position_size * sizing_input.portfolio_value
        risk_amount = position_value * stop_loss_pct
        
        return risk_amount
    
    def _calculate_sharpe(self, returns: List[float]) -> float:
        """Calculate Sharpe ratio from returns
        
        Args:
            returns: List of returns
        
        Returns:
            Sharpe ratio
        """
        if len(returns) < 2:
            return 0.0
        
        returns_array = np.array(returns)
        mean_return = np.mean(returns_array)
        std_return = np.std(returns_array)
        
        if std_return == 0:
            return 0.0
        
        # Annualized Sharpe (assuming daily returns)
        sharpe = (mean_return / std_return) * np.sqrt(252)
        
        return sharpe
    
    def update_trade_result(self, symbol: str, position_size: float, 
                          actual_return: float, method_used: SizingMethod,
                          sizing_input: SizingInput):
        """Update trade history with actual results
        
        Args:
            symbol: Trading symbol
            position_size: Position size used
            actual_return: Actual return achieved
            method_used: Sizing method that was used
            sizing_input: Original sizing input
        """
        trade_record = {
            'timestamp': datetime.now(),
            'symbol': symbol,
            'position_size': position_size,
            'actual_return': actual_return,
            'method_used': method_used.value,
            'signal_confidence': sizing_input.signal_confidence,
            'predicted_return': sizing_input.predicted_return,
            'volatility': sizing_input.volatility,
            'market_regime': sizing_input.market_regime
        }
        
        self.trade_history.append(trade_record)
        
        # Keep only recent history
        max_history = 1000
        if len(self.trade_history) > max_history:
            self.trade_history = self.trade_history[-max_history:]
        
        self.logger.debug(f"Trade result recorded: {symbol}, return: {actual_return:.4f}, size: {position_size:.4f}")
    
    def set_risk_multiplier(self, multiplier: float):
        """Set risk multiplier (typically called by risk manager)
        
        Args:
            multiplier: Risk multiplier (1.0 = normal, <1.0 = reduced risk)
        """
        self.risk_multiplier = max(0.1, min(multiplier, 2.0))  # Clamp between 10% and 200%
        self.logger.info(f"Risk multiplier updated to {self.risk_multiplier:.2f}")
    
    def get_sizing_stats(self) -> Dict[str, Any]:
        """Get statistics about position sizing performance
        
        Returns:
            Dictionary of sizing statistics
        """
        if not self.trade_history:
            return {'message': 'No trade history available'}
        
        df = pd.DataFrame(self.trade_history)
        
        # Overall stats
        total_trades = len(df)
        avg_position_size = df['position_size'].mean()
        avg_return = df['actual_return'].mean()
        win_rate = (df['actual_return'] > 0).mean()
        
        # Method performance
        method_stats = {}
        for method in df['method_used'].unique():
            method_df = df[df['method_used'] == method]
            method_stats[method] = {
                'trades': len(method_df),
                'avg_return': method_df['actual_return'].mean(),
                'win_rate': (method_df['actual_return'] > 0).mean(),
                'avg_size': method_df['position_size'].mean()
            }
        
        # Recent performance
        recent_df = df.tail(20) if len(df) >= 20 else df
        recent_sharpe = self._calculate_sharpe(recent_df['actual_return'].tolist())
        
        stats = {
            'total_trades': total_trades,
            'avg_position_size': avg_position_size,
            'avg_return': avg_return,
            'win_rate': win_rate,
            'recent_sharpe': recent_sharpe,
            'current_risk_multiplier': self.risk_multiplier,
            'method_performance': method_stats,
            'sizing_limits': {
                'min_size': self.min_position_size,
                'max_size': self.max_position_size,
                'base_risk': self.base_risk_per_trade
            }
        }
        
        return stats
    
    def optimize_parameters(self):
        """Optimize sizing parameters based on historical performance
        
        This is a placeholder for more sophisticated parameter optimization
        """
        if len(self.trade_history) < 50:
            self.logger.info("Insufficient trade history for parameter optimization")
            return
        
        # Simple optimization: adjust Kelly fraction based on recent performance
        recent_trades = self.trade_history[-30:]
        recent_returns = [trade['actual_return'] for trade in recent_trades]
        recent_sharpe = self._calculate_sharpe(recent_returns)
        
        if recent_sharpe > 1.5:
            # Good performance, can be more aggressive
            self.kelly_fraction = min(0.4, self.kelly_fraction * 1.1)
        elif recent_sharpe < 0.5:
            # Poor performance, be more conservative
            self.kelly_fraction = max(0.1, self.kelly_fraction * 0.9)
        
        self.logger.info(f"Kelly fraction adjusted to {self.kelly_fraction:.3f} based on recent Sharpe: {recent_sharpe:.2f}")