"""
Flow Chart Visualization System - Implementation
===========================================================

Creates the distinctive Flow charts with price display (top) and
Flow oscillator (bottom) showing green historical line, red future
prediction line, and blue confidence bands.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class FlowChart:
    """
    Flow Chart visualization system with advanced display.
    
    Components:
    - Price chart (top): Standard OHLC/candlestick
    - Flow oscillator (bottom): Predictive waveform display
    - Green line: Historical predicted median
    - Red line: Future predicted median  
    - Blue bands: Dynamic confidence intervals
    - White oscillator: Price action following actual price
    """
    
    def __init__(self, style: str = 'dark'):
        """
        Initialize Flow chart with professional styling.
        
        Args:
            style: 'dark' or 'light' theme
        """
        self.style = style
        self._setup_style()
        
        # Chart components configuration
        self.components = {
            "price_chart": {
                "height_ratio": 0.6,
                "show_volume": True
            },
            "flow_oscillator": {
                "height_ratio": 0.4,
                "zero_line": True
            },
            "green_line": {
                "color": "#00FF00",
                "width": 1.5,
                "label": "Historical Median"
            },
            "red_line": {
                "color": "#FF0000", 
                "width": 2.0,
                "label": "Future Prediction"
            },
            "blue_bands": {
                "color": "#0080FF",
                "alpha": 0.2,
                "label": "Confidence Bands"
            },
            "white_oscillator": {
                "color": "#FFFFFF" if style == 'dark' else "#000000",
                "width": 1.0,
                "label": "Price Oscillator"
            }
        }
    
    def _setup_style(self):
        """Setup chart styling for professional appearance"""
        
        if self.style == 'dark':
            plt.style.use('dark_background')
            self.bg_color = '#0a0a0a'
            self.grid_color = '#333333'
            self.text_color = '#FFFFFF'
        else:
            plt.style.use('default')
            self.bg_color = '#FFFFFF'
            self.grid_color = '#CCCCCC'
            self.text_color = '#000000'
    
    def render_single_timeframe(self, data: pd.DataFrame, 
                               flow_data: Dict,
                               timeframe: str,
                               symbol: str) -> plt.Figure:
        """
        Render a single timeframe Flow chart.
        
        Args:
            data: Price data (OHLC)
            flow_data: Flow analysis results
            timeframe: Timeframe label
            symbol: Ticker symbol
            
        Returns:
            Matplotlib figure
        """
        
        # Create figure with subplots
        fig = plt.figure(figsize=(14, 10), facecolor=self.bg_color)
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 2], hspace=0.05)
        
        # Price chart (top)
        ax_price = plt.subplot(gs[0])
        self._plot_price_chart(ax_price, data, symbol, timeframe)
        
        # Flow oscillator (bottom)
        ax_flow = plt.subplot(gs[1], sharex=ax_price)
        self._plot_flow_oscillator(ax_flow, data, flow_data)
        
        # Add header information
        self._add_header_info(fig, symbol, timeframe, flow_data)
        
        # Style adjustments
        self._style_axes([ax_price, ax_flow])
        
        plt.tight_layout()
        return fig
    
    def render_multi_timeframe_display(self, symbol: str,
                                      timeframe_data: Dict[str, Dict]) -> plt.Figure:
        """
        Render multi-timeframe workspace with 6+ charts in grid.
        
        Matches the professional multi-chart display showing different
        timeframes simultaneously.
        
        Args:
            symbol: Ticker symbol
            timeframe_data: Dictionary of timeframe -> (data, flow_data)
            
        Returns:
            Matplotlib figure with grid layout
        """
        
        # Standard timeframes to display
        display_timeframes = ['5min', '15min', '30min', '60min', '120min', '240min']
        
        # Create figure with 2x3 grid
        fig = plt.figure(figsize=(24, 16), facecolor=self.bg_color)
        gs = gridspec.GridSpec(2, 3, hspace=0.15, wspace=0.1)
        
        for idx, tf in enumerate(display_timeframes):
            if tf in timeframe_data:
                row = idx // 3
                col = idx % 3
                
                # Create subplot for this timeframe
                gs_sub = gridspec.GridSpecFromSubplotSpec(
                    2, 1, subplot_spec=gs[row, col],
                    height_ratios=[3, 2], hspace=0.02
                )
                
                # Price chart
                ax_price = plt.subplot(gs_sub[0])
                # Flow oscillator
                ax_flow = plt.subplot(gs_sub[1], sharex=ax_price)
                
                # Plot data
                data = timeframe_data[tf]['data']
                flow = timeframe_data[tf]['flow']
                
                self._plot_price_chart(ax_price, data, symbol, tf, compact=True)
                self._plot_flow_oscillator(ax_flow, data, flow, compact=True)
                
                # Add timeframe label
                ax_price.set_title(f"{tf.upper()}", fontsize=10, color=self.text_color)
                
                # Style
                self._style_axes([ax_price, ax_flow], compact=True)
        
        # Main title
        fig.suptitle(f"{symbol} - Multi-Timeframe Flow Analysis", 
                    fontsize=16, color=self.text_color, y=0.98)
        
        # Add timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        fig.text(0.99, 0.01, f"Rendered: {timestamp}", 
                ha='right', fontsize=8, color=self.text_color)
        
        plt.tight_layout()
        return fig
    
    def _plot_price_chart(self, ax: plt.Axes, data: pd.DataFrame,
                         symbol: str, timeframe: str, 
                         compact: bool = False):
        """Plot price chart with OHLC bars or candlesticks"""
        
        # Limit data for display
        display_bars = 100 if not compact else 50
        plot_data = data.tail(display_bars)
        
        # X-axis indices
        x = np.arange(len(plot_data))
        
        # Plot candlesticks
        for i, (idx, row) in enumerate(plot_data.iterrows()):
            color = '#00FF00' if row['Close'] >= row['Open'] else '#FF0000'
            
            # Body
            height = abs(row['Close'] - row['Open'])
            bottom = min(row['Close'], row['Open'])
            
            ax.add_patch(Rectangle((i-0.3, bottom), 0.6, height,
                                  facecolor=color, edgecolor=color, alpha=0.8))
            
            # Wicks
            ax.plot([i, i], [row['Low'], row['High']], 
                   color=color, linewidth=0.5, alpha=0.8)
        
        # Volume bars (if not compact)
        if not compact and 'Volume' in plot_data.columns:
            ax2 = ax.twinx()
            volumes = plot_data['Volume'].values
            ax2.bar(x, volumes, alpha=0.2, color='gray', width=0.8)
            ax2.set_ylabel('Volume', fontsize=8)
            ax2.yaxis.set_visible(not compact)
        
        # Labels
        if not compact:
            ax.set_ylabel('Price', fontsize=10)
        
        # Grid
        ax.grid(True, alpha=0.2, color=self.grid_color)
        ax.set_xlim(-1, len(plot_data))
    
    def _plot_flow_oscillator(self, ax: plt.Axes, data: pd.DataFrame,
                             flow_data: Dict, compact: bool = False):
        """
        Plot Flow oscillator with all components.
        
        This is the key innovation - showing predicted future path.
        """
        
        display_bars = 100 if not compact else 50
        plot_data = data.tail(display_bars)
        
        x = np.arange(len(plot_data))
        
        # White/Black oscillator (price-based)
        prices = plot_data['Close'].values
        price_oscillator = (prices - np.mean(prices)) / np.std(prices) if np.std(prices) > 0 else prices
        ax.plot(x, price_oscillator, 
               color=self.components['white_oscillator']['color'],
               linewidth=self.components['white_oscillator']['width'],
               label=self.components['white_oscillator']['label'] if not compact else None)
        
        # Green line - Historical predicted median
        if 'historical_median' in flow_data:
            historical = flow_data['historical_median'][-len(x):]
            ax.plot(x[:len(historical)], historical,
                   color=self.components['green_line']['color'],
                   linewidth=self.components['green_line']['width'],
                   label=self.components['green_line']['label'] if not compact else None)
        
        # Red line - Future predicted median
        if 'prediction' in flow_data:
            # Extend x-axis for future
            future_x = np.arange(len(x), len(x) + len(flow_data['prediction']))
            
            # Normalize prediction to oscillator scale
            pred = flow_data['prediction']
            if len(pred) > 0:
                pred_normalized = (pred - np.mean(prices)) / np.std(prices) if np.std(prices) > 0 else pred
                
                # Connect to last price point
                connection_x = [x[-1], future_x[0]]
                connection_y = [price_oscillator[-1], pred_normalized[0]]
                
                ax.plot(connection_x, connection_y,
                       color=self.components['red_line']['color'],
                       linewidth=self.components['red_line']['width'],
                       linestyle='--', alpha=0.5)
                
                ax.plot(future_x, pred_normalized,
                       color=self.components['red_line']['color'],
                       linewidth=self.components['red_line']['width'],
                       label=self.components['red_line']['label'] if not compact else None)
        
        # Blue confidence bands
        if 'upper_band' in flow_data and 'lower_band' in flow_data:
            upper = flow_data['upper_band']
            lower = flow_data['lower_band']
            
            if len(upper) > 0 and len(lower) > 0:
                # Normalize bands
                upper_norm = (upper - np.mean(prices)) / np.std(prices) if np.std(prices) > 0 else upper
                lower_norm = (lower - np.mean(prices)) / np.std(prices) if np.std(prices) > 0 else lower
                
                # Extend to future
                future_x = np.arange(len(x), len(x) + len(upper_norm))
                
                ax.fill_between(future_x, lower_norm, upper_norm,
                              color=self.components['blue_bands']['color'],
                              alpha=self.components['blue_bands']['alpha'],
                              label=self.components['blue_bands']['label'] if not compact else None)
        
        # Zero line
        ax.axhline(y=0, color=self.grid_color, linestyle='-', linewidth=0.5, alpha=0.5)
        
        # Labels and legend
        if not compact:
            ax.set_ylabel('Flow Oscillator', fontsize=10)
            ax.set_xlabel('Time', fontsize=10)
            ax.legend(loc='upper left', fontsize=8)
        
        # Grid
        ax.grid(True, alpha=0.2, color=self.grid_color)
    
    def _add_header_info(self, fig: plt.Figure, symbol: str,
                        timeframe: str, flow_data: Dict):
        """Add header information to chart"""
        
        # Title with symbol and timeframe
        title = f"{symbol} - {timeframe.upper()} Flow Analysis"
        fig.suptitle(title, fontsize=14, color=self.text_color, y=0.98)
        
        # Optimization status (like in screenshots)
        status = flow_data.get('optimization_status', 'Success')
        status_color = '#00FF00' if status == 'Success' else '#FF0000'
        
        fig.text(0.02, 0.96, f"Status: {status}", 
                fontsize=10, color=status_color)
        
        # Confidence level
        confidence = flow_data.get('confidence', 0)
        conf_text = f"Confidence: {confidence:.1%}"
        conf_color = '#00FF00' if confidence > 0.7 else '#FFFF00' if confidence > 0.5 else '#FF0000'
        
        fig.text(0.02, 0.94, conf_text, fontsize=10, color=conf_color)
        
        # Prediction direction
        direction = flow_data.get('direction', 'NEUTRAL')
        dir_color = '#00FF00' if direction == 'LONG' else '#FF0000' if direction == 'SHORT' else '#FFFF00'
        
        fig.text(0.02, 0.92, f"Signal: {direction}", 
                fontsize=10, color=dir_color)
        
        # Timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        fig.text(0.98, 0.96, f"Rendered: {timestamp}", 
                ha='right', fontsize=8, color=self.text_color)
    
    def _style_axes(self, axes: List[plt.Axes], compact: bool = False):
        """Apply consistent styling to axes"""
        
        for ax in axes:
            ax.set_facecolor(self.bg_color)
            ax.tick_params(colors=self.text_color, labelsize=8 if compact else 10)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_color(self.grid_color)
            ax.spines['left'].set_color(self.grid_color)
    
    def plot_entry_exit_signals(self, ax: plt.Axes, signals: List[Dict]):
        """
        Overlay entry/exit signals on chart.
        
        BUY when price touches lower blue band.
        SELL when price touches upper blue band.
        """
        
        for signal in signals:
            x = signal.get('index', 0)
            price = signal.get('price', 0)
            signal_type = signal.get('type', 'BUY')
            
            if signal_type == 'BUY':
                ax.scatter(x, price, color='#00FF00', s=100, 
                          marker='^', zorder=5, alpha=0.8)
                ax.annotate('BUY', (x, price), xytext=(x, price*0.98),
                          ha='center', fontsize=8, color='#00FF00')
            
            elif signal_type == 'SELL':
                ax.scatter(x, price, color='#FF0000', s=100,
                          marker='v', zorder=5, alpha=0.8)
                ax.annotate('SELL', (x, price), xytext=(x, price*1.02),
                          ha='center', fontsize=8, color='#FF0000')
    
    def save_chart(self, fig: plt.Figure, filename: str, dpi: int = 100):
        """Save chart to file"""
        
        fig.savefig(filename, dpi=dpi, facecolor=self.bg_color,
                   edgecolor='none', bbox_inches='tight')
        print(f"Chart saved to {filename}")