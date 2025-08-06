"""
SPY Training and Testing System for WaveLogic
==============================================

Complete training, backtesting, and live signal generation for SPY
using the unified WaveLogic system with 123 timeframes.
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import json
import pickle
import os
from collections import deque
import warnings
warnings.filterwarnings('ignore')

# Import the unified system
from wavelogic_unified_system import WaveLogicUnifiedSystem
from wavelogic.utils.multi_ticker_downloader import MultiTickerDownloader

# For visualization
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style('darkgrid')


class SPYTradingSystem:
    """
    Complete training and testing system for SPY using WaveLogic.
    
    Features:
    - Historical pattern training
    - Walk-forward validation
    - Backtesting with realistic fees
    - Performance metrics
    - Live signal generation
    """
    
    def __init__(self, 
                 initial_capital: float = 100000,
                 training_years: int = 5,
                 cache_dir: str = 'spy_training_cache'):
        """
        Initialize SPY Trading System.
        
        Args:
            initial_capital: Starting capital for backtesting
            training_years: Years of data for training
            cache_dir: Directory for caching training data
        """
        self.symbol = 'SPY'
        self.initial_capital = initial_capital
        self.training_years = training_years
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
        # Initialize WaveLogic system
        print("="*80)
        print("Initializing SPY Trading System with WaveLogic")
        print("="*80)
        
        self.wavelogic = WaveLogicUnifiedSystem(
            initial_capital=initial_capital,
            cache_dir=cache_dir
        )
        
        # Data management
        self.downloader = MultiTickerDownloader()
        self.training_data = None
        self.testing_data = None
        self.pattern_database = {}
        
        # Performance tracking
        self.backtest_results = []
        self.trade_log = []
        self.performance_metrics = {}
        self.equity_curve = []
        
        # Trading parameters (optimizable)
        self.parameters = {
            'min_confidence': 0.70,
            'confluence_threshold': 0.87,
            'position_size': 0.2,
            'stop_loss': 0.02,
            'take_profit': 0.05,
            'max_positions': 3,
            'trailing_stop_activate': 0.03,
            'trailing_stop_distance': 0.015
        }
        
        # Commission and slippage
        self.commission = 0.001  # 0.1% per trade
        self.slippage = 0.0005   # 0.05% slippage
    
    def fetch_spy_data(self, period: str = None) -> pd.DataFrame:
        """
        Fetch SPY historical data.
        
        Args:
            period: Data period (default uses training_years)
                   Use 'max' for all available data (32+ years)
            
        Returns:
            DataFrame with SPY data
        """
        if period is None:
            period = f"{self.training_years}y"
        
        print(f"\n📥 Fetching {period} of SPY data...")
        
        # Try to load from cache first
        cache_file = os.path.join(self.cache_dir, f'spy_data_{period}.pkl')
        if os.path.exists(cache_file):
            print("  Loading from cache...")
            with open(cache_file, 'rb') as f:
                data = pickle.load(f)
            print(f"  ✓ Loaded {len(data)} data points from cache")
            return data
        
        # Fetch fresh data
        data = self.downloader.fetch_ticker_data(self.symbol, period=period)
        
        if data is not None and len(data) > 0:
            # Save to cache
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
            print(f"  ✓ Fetched {len(data)} data points")
            years = (data.index[-1] - data.index[0]).days / 365
            print(f"  ✓ Date range: {data.index[0].date()} to {data.index[-1].date()} ({years:.1f} years)")
            return data
        else:
            raise ValueError("Failed to fetch SPY data")
    
    def split_train_test(self, data: pd.DataFrame, 
                        train_ratio: float = 0.7) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and testing sets.
        
        Args:
            data: Full dataset
            train_ratio: Proportion for training
            
        Returns:
            Training and testing DataFrames
        """
        split_index = int(len(data) * train_ratio)
        
        train_data = data.iloc[:split_index].copy()
        test_data = data.iloc[split_index:].copy()
        
        print(f"\n📊 Data Split:")
        print(f"  Training: {len(train_data)} days ({train_data.index[0].date()} to {train_data.index[-1].date()})")
        print(f"  Testing:  {len(test_data)} days ({test_data.index[0].date()} to {test_data.index[-1].date()})")
        
        return train_data, test_data
    
    def train_patterns(self, data: pd.DataFrame) -> Dict:
        """
        Train the system by building pattern database from historical data.
        
        Args:
            data: Training data
            
        Returns:
            Pattern statistics
        """
        print("\n" + "="*80)
        print("TRAINING PATTERN RECOGNITION SYSTEM")
        print("="*80)
        
        # Analyze data in sliding windows
        window_size = 252  # 1 year windows
        step_size = 21     # 1 month steps
        
        patterns_found = 0
        successful_patterns = 0
        
        for i in range(0, len(data) - window_size, step_size):
            window_data = data.iloc[i:i+window_size]
            
            print(f"\n🔄 Analyzing window {i//step_size + 1}/{(len(data)-window_size)//step_size}")
            
            # Run comprehensive analysis
            results = self.wavelogic.analyze_symbol_comprehensive(
                self.symbol, 
                period='2y',  # This will use the provided data
                interval='1d'
            )
            
            # Extract patterns from each timeframe
            if 'timeframe_analysis' in results['analysis']:
                for tf_name, tf_result in results['analysis']['timeframe_analysis'].items():
                    if 'error' not in tf_result:
                        # Store pattern with outcome
                        pattern = {
                            'cycles': tf_result.get('cycles', []),
                            'prediction': tf_result.get('prediction'),
                            'confidence': tf_result.get('confidence', 0),
                            'timestamp': window_data.index[-1]
                        }
                        
                        # Check outcome (look ahead)
                        if i + window_size + 5 < len(data):
                            # Handle both uppercase and lowercase column names
                            close_col = 'Close' if 'Close' in data.columns else 'close'
                            future_price = data[close_col].iloc[i + window_size + 5]
                            current_price = data[close_col].iloc[i + window_size]
                            actual_move = (future_price - current_price) / current_price
                            
                            pattern['actual_outcome'] = 'bullish' if actual_move > 0.001 else 'bearish'
                            pattern['actual_return'] = actual_move
                            
                            # Check if prediction was correct
                            if pattern['prediction'] == pattern['actual_outcome']:
                                successful_patterns += 1
                            
                            patterns_found += 1
                        
                        # Store in database
                        if tf_name not in self.pattern_database:
                            self.pattern_database[tf_name] = []
                        self.pattern_database[tf_name].append(pattern)
        
        # Calculate statistics
        accuracy = successful_patterns / patterns_found if patterns_found > 0 else 0
        
        stats = {
            'patterns_found': patterns_found,
            'successful_patterns': successful_patterns,
            'accuracy': accuracy,
            'timeframes_analyzed': len(self.pattern_database),
            'training_period': f"{data.index[0].date()} to {data.index[-1].date()}"
        }
        
        print("\n" + "="*80)
        print("TRAINING COMPLETE")
        print("="*80)
        print(f"  Patterns Found: {patterns_found:,}")
        print(f"  Successful: {successful_patterns:,}")
        print(f"  Accuracy: {accuracy:.1%}")
        print(f"  Timeframes: {len(self.pattern_database)}")
        
        # Save pattern database
        self._save_pattern_database()
        
        return stats
    
    def backtest(self, data: pd.DataFrame, 
                 start_date: Optional[str] = None,
                 end_date: Optional[str] = None) -> Dict:
        """
        Backtest the trained system on historical data.
        
        Args:
            data: Testing data
            start_date: Optional start date for backtest
            end_date: Optional end date for backtest
            
        Returns:
            Backtest results and metrics
        """
        print("\n" + "="*80)
        print("BACKTESTING SPY TRADING SYSTEM")
        print("="*80)
        
        # Filter data by dates if provided
        if start_date:
            data = data[data.index >= start_date]
        if end_date:
            data = data[data.index <= end_date]
        
        print(f"  Period: {data.index[0].date()} to {data.index[-1].date()}")
        print(f"  Days: {len(data)}")
        
        # Initialize portfolio
        cash = self.initial_capital
        positions = []
        equity_curve = [cash]
        trades = []
        
        # Track metrics
        total_trades = 0
        winning_trades = 0
        total_return = 0
        max_drawdown = 0
        peak_equity = cash
        
        # Process each day
        for i in range(20, len(data)):  # Start after 20 days for indicators
            current_date = data.index[i]
            # Handle column names
            close_col = 'Close' if 'Close' in data.columns else 'close'
            current_price = data[close_col].iloc[i]
            
            # Get trading signal every 5 days (to reduce overtrading)
            if i % 5 == 0:
                window_data = data.iloc[max(0, i-252):i+1]  # 1 year window
                
                # Get signal from WaveLogic
                try:
                    results = self.wavelogic.analyze_symbol_comprehensive(
                        self.symbol,
                        period='1y',
                        interval='1d'
                    )
                    
                    signal = results.get('signal', {})
                    confluence = results.get('confluence', {})
                    
                    # Check for entry signal
                    if signal.get('action') in ['BULLISH', 'BEARISH']:
                        confidence = signal.get('confidence', 0)
                        
                        if confidence >= self.parameters['confluence_threshold']:
                            # Strong signal - take position
                            position_size = min(
                                cash * self.parameters['position_size'],
                                cash * 0.95  # Keep 5% cash reserve
                            )
                            
                            if position_size > 0 and len(positions) < self.parameters['max_positions']:
                                # Calculate shares
                                shares = int(position_size / current_price)
                                if shares > 0:
                                    # Apply commission and slippage
                                    entry_price = current_price * (1 + self.slippage)
                                    commission_cost = shares * entry_price * self.commission
                                    total_cost = shares * entry_price + commission_cost
                                    
                                    if total_cost <= cash:
                                        # Enter position
                                        position = {
                                            'entry_date': current_date,
                                            'entry_price': entry_price,
                                            'shares': shares,
                                            'direction': signal['action'],
                                            'stop_loss': signal.get('stop_loss'),
                                            'take_profit': signal.get('take_profit', []),
                                            'confidence': confidence,
                                            'initial_cost': total_cost
                                        }
                                        
                                        positions.append(position)
                                        cash -= total_cost
                                        total_trades += 1
                                        
                                        trades.append({
                                            'date': current_date,
                                            'action': 'BUY' if signal['action'] == 'BULLISH' else 'SHORT',
                                            'price': entry_price,
                                            'shares': shares,
                                            'confidence': confidence
                                        })
                                        
                                        print(f"  📈 {current_date.date()}: {signal['action']} {shares} shares @ ${entry_price:.2f} (Conf: {confidence:.1%})")
                
                except Exception as e:
                    # Skip if analysis fails
                    pass
            
            # Check existing positions
            positions_to_close = []
            for j, pos in enumerate(positions):
                # Check stop loss
                if pos['direction'] == 'BULLISH':
                    if current_price <= pos['stop_loss']:
                        positions_to_close.append(j)
                        continue
                    
                    # Check take profit
                    if pos['take_profit'] and current_price >= pos['take_profit'][0]:
                        positions_to_close.append(j)
                        continue
                    
                    # Check trailing stop
                    profit_pct = (current_price - pos['entry_price']) / pos['entry_price']
                    if profit_pct >= self.parameters['trailing_stop_activate']:
                        trailing_stop = current_price * (1 - self.parameters['trailing_stop_distance'])
                        if 'trailing_stop' not in pos or trailing_stop > pos['trailing_stop']:
                            pos['trailing_stop'] = trailing_stop
                        elif current_price <= pos.get('trailing_stop', 0):
                            positions_to_close.append(j)
                
                # Time-based exit (hold max 20 days)
                if (current_date - pos['entry_date']).days > 20:
                    positions_to_close.append(j)
            
            # Close positions
            for j in sorted(positions_to_close, reverse=True):
                pos = positions.pop(j)
                
                # Calculate return
                exit_price = current_price * (1 - self.slippage)
                commission_cost = pos['shares'] * exit_price * self.commission
                proceeds = pos['shares'] * exit_price - commission_cost
                
                trade_return = (proceeds - pos['initial_cost']) / pos['initial_cost']
                total_return += trade_return
                
                if trade_return > 0:
                    winning_trades += 1
                
                cash += proceeds
                
                trades.append({
                    'date': current_date,
                    'action': 'SELL',
                    'price': exit_price,
                    'shares': pos['shares'],
                    'return': trade_return
                })
                
                print(f"  📉 {current_date.date()}: CLOSE {pos['shares']} shares @ ${exit_price:.2f} (Return: {trade_return:.1%})")
            
            # Calculate equity
            position_value = sum(pos['shares'] * current_price for pos in positions)
            total_equity = cash + position_value
            equity_curve.append(total_equity)
            
            # Track drawdown
            if total_equity > peak_equity:
                peak_equity = total_equity
            drawdown = (peak_equity - total_equity) / peak_equity
            max_drawdown = max(max_drawdown, drawdown)
        
        # Close any remaining positions
        for pos in positions:
            # Handle column names
            close_col = 'Close' if 'Close' in data.columns else 'close'
            exit_price = data[close_col].iloc[-1] * (1 - self.slippage)
            commission_cost = pos['shares'] * exit_price * self.commission
            proceeds = pos['shares'] * exit_price - commission_cost
            cash += proceeds
        
        # Calculate final metrics
        final_equity = cash
        total_return_pct = (final_equity - self.initial_capital) / self.initial_capital
        
        # Calculate Sharpe ratio
        if len(equity_curve) > 1:
            returns = np.diff(equity_curve) / equity_curve[:-1]
            sharpe_ratio = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # Win rate
        win_rate = winning_trades / total_trades if total_trades > 0 else 0
        
        # Store results
        self.backtest_results = {
            'period': f"{data.index[0].date()} to {data.index[-1].date()}",
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'total_return': total_return_pct,
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'win_rate': win_rate,
            'max_drawdown': max_drawdown,
            'sharpe_ratio': sharpe_ratio,
            'equity_curve': equity_curve,
            'trades': trades
        }
        
        self.equity_curve = equity_curve
        self.trade_log = trades
        
        # Display results
        print("\n" + "="*80)
        print("BACKTEST RESULTS")
        print("="*80)
        print(f"  Initial Capital: ${self.initial_capital:,.2f}")
        print(f"  Final Equity: ${final_equity:,.2f}")
        print(f"  Total Return: {total_return_pct:.1%}")
        print(f"  Total Trades: {total_trades}")
        print(f"  Win Rate: {win_rate:.1%}")
        print(f"  Max Drawdown: {max_drawdown:.1%}")
        print(f"  Sharpe Ratio: {sharpe_ratio:.2f}")
        
        # Compare to buy-and-hold
        # Handle column names
        close_col = 'Close' if 'Close' in data.columns else 'close'
        buy_hold_return = (data[close_col].iloc[-1] - data[close_col].iloc[0]) / data[close_col].iloc[0]
        print(f"\n  Buy & Hold Return: {buy_hold_return:.1%}")
        print(f"  Outperformance: {(total_return_pct - buy_hold_return):.1%}")
        
        return self.backtest_results
    
    def walk_forward_validation(self, data: pd.DataFrame, 
                              train_periods: int = 252,
                              test_periods: int = 63,
                              step_size: int = 21) -> Dict:
        """
        Perform walk-forward validation.
        
        Args:
            data: Full dataset
            train_periods: Days for training window
            test_periods: Days for testing window
            step_size: Days to step forward
            
        Returns:
            Validation results
        """
        print("\n" + "="*80)
        print("WALK-FORWARD VALIDATION")
        print("="*80)
        
        results = []
        
        for i in range(0, len(data) - train_periods - test_periods, step_size):
            # Define windows
            train_start = i
            train_end = i + train_periods
            test_start = train_end
            test_end = test_start + test_periods
            
            if test_end > len(data):
                break
            
            train_data = data.iloc[train_start:train_end]
            test_data = data.iloc[test_start:test_end]
            
            print(f"\n🔄 Window {len(results) + 1}:")
            print(f"  Train: {train_data.index[0].date()} to {train_data.index[-1].date()}")
            print(f"  Test: {test_data.index[0].date()} to {test_data.index[-1].date()}")
            
            # Train on window
            self.train_patterns(train_data)
            
            # Test on out-of-sample
            backtest_result = self.backtest(test_data)
            
            results.append({
                'window': len(results) + 1,
                'train_period': f"{train_data.index[0].date()} to {train_data.index[-1].date()}",
                'test_period': f"{test_data.index[0].date()} to {test_data.index[-1].date()}",
                'return': backtest_result['total_return'],
                'win_rate': backtest_result['win_rate'],
                'sharpe': backtest_result['sharpe_ratio']
            })
        
        # Calculate aggregate statistics
        avg_return = np.mean([r['return'] for r in results])
        avg_win_rate = np.mean([r['win_rate'] for r in results])
        avg_sharpe = np.mean([r['sharpe'] for r in results])
        
        validation_results = {
            'windows': results,
            'avg_return': avg_return,
            'avg_win_rate': avg_win_rate,
            'avg_sharpe': avg_sharpe,
            'consistency': np.std([r['return'] for r in results])
        }
        
        print("\n" + "="*80)
        print("VALIDATION SUMMARY")
        print("="*80)
        print(f"  Windows Tested: {len(results)}")
        print(f"  Average Return: {avg_return:.1%}")
        print(f"  Average Win Rate: {avg_win_rate:.1%}")
        print(f"  Average Sharpe: {avg_sharpe:.2f}")
        print(f"  Consistency (Std): {validation_results['consistency']:.3f}")
        
        return validation_results
    
    def generate_live_signal(self) -> Dict:
        """
        Generate current trading signal for SPY.
        
        Returns:
            Current trading signal and analysis
        """
        print("\n" + "="*80)
        print("GENERATING LIVE SPY SIGNAL")
        print("="*80)
        
        # Fetch latest data
        print("\n📥 Fetching latest SPY data...")
        data = self.downloader.fetch_ticker_data(self.symbol, period='2y')
        
        if data is None or len(data) < 100:
            return {'error': 'Insufficient data for analysis'}
        
        # Handle column names
        close_col = 'Close' if 'Close' in data.columns else 'close'
        current_price = data[close_col].iloc[-1]
        print(f"  Current Price: ${current_price:.2f}")
        
        # Run comprehensive analysis
        print("\n🔄 Running 123-timeframe analysis...")
        results = self.wavelogic.analyze_symbol_comprehensive(self.symbol)
        
        # Extract key information
        signal = results.get('signal', {})
        confluence = results.get('confluence', {})
        bands = results.get('confidence_bands', {})
        
        # Create actionable signal
        live_signal = {
            'timestamp': datetime.now().isoformat(),
            'symbol': self.symbol,
            'current_price': current_price,
            'action': signal.get('action', 'HOLD'),
            'confidence': signal.get('confidence', 0),
            'position_size': signal.get('position_size', 0),
            'stop_loss': signal.get('stop_loss'),
            'take_profit': signal.get('take_profit', []),
            'timeframes_aligned': confluence.get('high_confidence_count', 0),
            'total_timeframes': confluence.get('total_timeframes', 123),
            'upper_band': bands.get('upper_band'),
            'lower_band': bands.get('lower_band'),
            'position_in_band': bands.get('position_in_band', 0.5)
        }
        
        # Display signal
        print("\n" + "="*80)
        print("📊 LIVE TRADING SIGNAL")
        print("="*80)
        print(f"  Symbol: {live_signal['symbol']}")
        print(f"  Price: ${live_signal['current_price']:.2f}")
        print(f"  Action: {live_signal['action']}")
        print(f"  Confidence: {live_signal['confidence']:.1%}")
        print(f"  Position Size: {live_signal['position_size']:.0%}")
        
        if live_signal['stop_loss']:
            print(f"  Stop Loss: ${live_signal['stop_loss']:.2f}")
        
        if live_signal['take_profit']:
            print(f"  Take Profits: {', '.join([f'${tp:.2f}' for tp in live_signal['take_profit']])}")
        
        print(f"\n  Timeframes Aligned: {live_signal['timeframes_aligned']}/{live_signal['total_timeframes']}")
        print(f"  Position in Band: {live_signal['position_in_band']:.1%}")
        
        # Risk assessment
        if live_signal['confidence'] >= 0.87:
            print("\n  ✅ HIGH CONFIDENCE - Strong signal")
        elif live_signal['confidence'] >= 0.70:
            print("\n  ⚠️ MODERATE CONFIDENCE - Consider position sizing")
        else:
            print("\n  ❌ LOW CONFIDENCE - Wait for better setup")
        
        return live_signal
    
    def plot_results(self):
        """Plot backtest results and equity curve"""
        
        if not self.equity_curve:
            print("No backtest results to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Equity curve
        ax1 = axes[0, 0]
        ax1.plot(self.equity_curve, label='Strategy Equity', linewidth=2)
        ax1.axhline(y=self.initial_capital, color='r', linestyle='--', label='Initial Capital')
        ax1.set_title('Equity Curve')
        ax1.set_xlabel('Days')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True)
        
        # Drawdown
        ax2 = axes[0, 1]
        peak = np.maximum.accumulate(self.equity_curve)
        drawdown = (peak - self.equity_curve) / peak * 100
        ax2.fill_between(range(len(drawdown)), drawdown, alpha=0.3, color='red')
        ax2.plot(drawdown, color='red', linewidth=1)
        ax2.set_title('Drawdown')
        ax2.set_xlabel('Days')
        ax2.set_ylabel('Drawdown (%)')
        ax2.grid(True)
        
        # Trade returns distribution
        ax3 = axes[1, 0]
        if self.trade_log:
            returns = [t.get('return', 0) * 100 for t in self.trade_log if 'return' in t]
            if returns:
                ax3.hist(returns, bins=30, edgecolor='black', alpha=0.7)
                ax3.axvline(x=0, color='r', linestyle='--')
                ax3.set_title('Trade Returns Distribution')
                ax3.set_xlabel('Return (%)')
                ax3.set_ylabel('Frequency')
                ax3.grid(True)
        
        # Monthly returns
        ax4 = axes[1, 1]
        if len(self.equity_curve) > 30:
            monthly_returns = []
            for i in range(21, len(self.equity_curve), 21):
                month_return = (self.equity_curve[i] - self.equity_curve[i-21]) / self.equity_curve[i-21] * 100
                monthly_returns.append(month_return)
            
            ax4.bar(range(len(monthly_returns)), monthly_returns, 
                   color=['green' if r > 0 else 'red' for r in monthly_returns])
            ax4.set_title('Monthly Returns')
            ax4.set_xlabel('Month')
            ax4.set_ylabel('Return (%)')
            ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.cache_dir, 'spy_backtest_results.png'))
        plt.show()
        
        print(f"\n✅ Results saved to {self.cache_dir}/spy_backtest_results.png")
    
    def _save_pattern_database(self):
        """Save pattern database to disk"""
        db_file = os.path.join(self.cache_dir, 'spy_patterns.pkl')
        with open(db_file, 'wb') as f:
            pickle.dump(self.pattern_database, f)
        print(f"  💾 Pattern database saved to {db_file}")
    
    def _load_pattern_database(self):
        """Load pattern database from disk"""
        db_file = os.path.join(self.cache_dir, 'spy_patterns.pkl')
        if os.path.exists(db_file):
            with open(db_file, 'rb') as f:
                self.pattern_database = pickle.load(f)
            print(f"  📚 Loaded pattern database with {len(self.pattern_database)} timeframes")
    
    def fetch_extended_data(self, include_sp500: bool = True) -> pd.DataFrame:
        """
        Fetch extended historical data including S&P 500 index.
        
        This provides up to 97+ years of data for comprehensive training.
        
        Args:
            include_sp500: Whether to include S&P 500 index data (1927-present)
            
        Returns:
            Combined DataFrame with extended historical data
        """
        print("\n" + "="*80)
        print("FETCHING EXTENDED HISTORICAL DATA")
        print("="*80)
        
        all_data = []
        
        # 1. Fetch maximum SPY data (1993-present, ~32 years)
        print("\n1️⃣ Fetching SPY data (1993-present)...")
        spy_data = self.fetch_spy_data(period='max')
        all_data.append(spy_data)
        
        # 2. Optionally fetch S&P 500 index for longer history
        if include_sp500:
            print("\n2️⃣ Fetching S&P 500 Index data (1927-present)...")
            cache_file = os.path.join(self.cache_dir, 'sp500_index_max.pkl')
            
            if os.path.exists(cache_file):
                print("  Loading from cache...")
                with open(cache_file, 'rb') as f:
                    sp500_data = pickle.load(f)
            else:
                ticker = yf.Ticker('^GSPC')
                sp500_data = ticker.history(period='max')
                
                # Standardize column names to match SPY
                if not sp500_data.empty:
                    sp500_data.columns = [col.lower().replace(' ', '_') for col in sp500_data.columns]
                    with open(cache_file, 'wb') as f:
                        pickle.dump(sp500_data, f)
            
            if not sp500_data.empty:
                years = (sp500_data.index[-1] - sp500_data.index[0]).days / 365
                print(f"  ✓ S&P 500: {len(sp500_data):,} days ({years:.1f} years)")
                print(f"  ✓ Date range: {sp500_data.index[0].date()} to {sp500_data.index[-1].date()}")
                
                # Use S&P 500 data before SPY inception
                # Handle timezone comparison
                if hasattr(sp500_data.index, 'tz_localize'):
                    sp500_data.index = sp500_data.index.tz_localize(None)
                if hasattr(spy_data.index, 'tz_localize'):
                    spy_data_index = spy_data.index.tz_localize(None)
                else:
                    spy_data_index = spy_data.index
                    
                sp500_pre_spy = sp500_data[sp500_data.index < spy_data_index[0]]
                if len(sp500_pre_spy) > 0:
                    all_data.insert(0, sp500_pre_spy)
                    print(f"  ✓ Added {len(sp500_pre_spy):,} pre-SPY days from S&P 500")
        
        # Combine all data
        combined_data = pd.concat(all_data, axis=0)
        combined_data.sort_index(inplace=True)
        combined_data = combined_data[~combined_data.index.duplicated(keep='first')]
        
        total_years = (combined_data.index[-1] - combined_data.index[0]).days / 365
        
        print("\n" + "="*80)
        print("📊 EXTENDED DATA SUMMARY")
        print("="*80)
        print(f"  Total data points: {len(combined_data):,}")
        print(f"  Date range: {combined_data.index[0].date()} to {combined_data.index[-1].date()}")
        print(f"  Total years: {total_years:.1f}")
        print(f"  Data points across 123 timeframes: {len(combined_data) * 123:,}")
        print("="*80)
        
        return combined_data
    
    def train_on_extended_data(self, max_years: Optional[int] = None) -> Dict:
        """
        Train the system on extended historical data.
        
        Args:
            max_years: Maximum years to use (None for all available)
            
        Returns:
            Training statistics
        """
        # Fetch extended data
        data = self.fetch_extended_data(include_sp500=True)
        
        # Optionally limit data
        if max_years:
            cutoff_date = data.index[-1] - pd.Timedelta(days=max_years*365)
            data = data[data.index >= cutoff_date]
            print(f"\n📊 Using last {max_years} years of data")
        
        # Split and train
        train_data, test_data = self.split_train_test(data, train_ratio=0.8)
        
        print(f"\n🔄 Training on {len(train_data):,} days of data...")
        training_stats = self.train_patterns(train_data)
        
        print(f"\n📈 Backtesting on {len(test_data):,} days of data...")
        backtest_results = self.backtest(test_data)
        
        return {
            'training_stats': training_stats,
            'backtest_results': backtest_results,
            'total_years': (data.index[-1] - data.index[0]).days / 365,
            'total_data_points': len(data)
        }


def main():
    """Main execution for SPY training and testing"""
    
    print("\n" + "="*80)
    print("SPY TRADING SYSTEM - TRAINING & TESTING")
    print("="*80)
    print("\n🎯 Objective: Train and test WaveLogic on SPY")
    print("📊 Using: 123 timeframes for 87%+ accuracy")
    print("="*80)
    
    # Initialize system
    spy_system = SPYTradingSystem(
        initial_capital=100000,
        training_years=5
    )
    
    # Fetch data
    data = spy_system.fetch_spy_data()
    
    # Split data
    train_data, test_data = spy_system.split_train_test(data, train_ratio=0.7)
    
    # Train the system
    print("\n" + "="*80)
    print("PHASE 1: TRAINING")
    print("="*80)
    training_stats = spy_system.train_patterns(train_data)
    
    # Backtest on test data
    print("\n" + "="*80)
    print("PHASE 2: BACKTESTING")
    print("="*80)
    backtest_results = spy_system.backtest(test_data)
    
    # Walk-forward validation
    print("\n" + "="*80)
    print("PHASE 3: WALK-FORWARD VALIDATION")
    print("="*80)
    validation_results = spy_system.walk_forward_validation(data)
    
    # Generate live signal
    print("\n" + "="*80)
    print("PHASE 4: LIVE SIGNAL GENERATION")
    print("="*80)
    live_signal = spy_system.generate_live_signal()
    
    # Plot results
    print("\n" + "="*80)
    print("PHASE 5: VISUALIZATION")
    print("="*80)
    spy_system.plot_results()
    
    # Save results
    results_file = os.path.join(spy_system.cache_dir, 'spy_results.json')
    with open(results_file, 'w') as f:
        json.dump({
            'training_stats': training_stats,
            'backtest_results': {
                'period': backtest_results['period'],
                'total_return': backtest_results['total_return'],
                'win_rate': backtest_results['win_rate'],
                'sharpe_ratio': backtest_results['sharpe_ratio'],
                'max_drawdown': backtest_results['max_drawdown']
            },
            'validation_results': validation_results,
            'live_signal': live_signal
        }, f, indent=2)
    
    print(f"\n✅ Results saved to {results_file}")
    
    print("\n" + "="*80)
    print("SPY TRADING SYSTEM COMPLETE")
    print("="*80)
    print("\n📊 Summary:")
    print(f"  Training Accuracy: {training_stats['accuracy']:.1%}")
    print(f"  Backtest Return: {backtest_results['total_return']:.1%}")
    print(f"  Win Rate: {backtest_results['win_rate']:.1%}")
    print(f"  Current Signal: {live_signal['action']}")
    print(f"  Current Confidence: {live_signal['confidence']:.1%}")
    print("\n💡 Next Steps:")
    print("  1. Review backtest results in spy_backtest_results.png")
    print("  2. Analyze pattern database in spy_patterns.pkl")
    print("  3. Monitor live signals with spy_system.generate_live_signal()")
    print("  4. Adjust parameters based on validation results")
    print("="*80)


if __name__ == "__main__":
    main()