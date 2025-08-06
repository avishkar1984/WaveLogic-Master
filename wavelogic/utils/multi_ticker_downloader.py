"""
Multi-Ticker Data Downloader with Parallel Processing
Enhanced version supporting multiple data sources and parallel fetching
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
import multiprocessing as mp
from functools import partial
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Optional, Union
import time
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MultiTickerDownloader:
    """Enhanced multi-ticker data downloader with parallel processing and caching"""
    
    def __init__(self, 
                 data_dir: str = "./data",
                 cache_enabled: bool = True,
                 cache_expiry_hours: int = 24):
        """
        Initialize the multi-ticker downloader
        
        Args:
            data_dir: Directory to store cached data
            cache_enabled: Whether to use caching
            cache_expiry_hours: Hours before cache expires
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_enabled = cache_enabled
        self.cache_expiry_hours = cache_expiry_hours
        
    def fetch_ticker_data(self, 
                         ticker: str, 
                         period: str = '2y', 
                         interval: str = '1d',
                         source: str = 'yfinance',
                         **kwargs) -> pd.DataFrame:
        """
        Fetch data for a single ticker
        
        Args:
            ticker: Ticker symbol
            period: Time period ('1y', '2y', '5y', etc.)
            interval: Data interval ('1d', '1h', etc.)
            source: Data source ('yfinance', 'polygon')
            **kwargs: Additional parameters for specific sources
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            # Check cache first
            if self.cache_enabled:
                cached_data = self._load_from_cache(ticker, period, interval, source)
                if cached_data is not None:
                    logger.info(f"Loaded {ticker} from cache")
                    return cached_data
            
            # Fetch fresh data
            logger.info(f"Fetching fresh data for {ticker} from {source}")
            
            if source == 'yfinance':
                data = self._fetch_yfinance(ticker, period, interval, **kwargs)
            elif source == 'polygon':
                data = self._fetch_polygon(ticker, period, interval, **kwargs)
            else:
                raise ValueError(f"Unsupported data source: {source}")
            
            # Validate and clean data
            data = self._validate_and_clean_data(data, ticker)
            
            # Cache the data
            if self.cache_enabled and not data.empty:
                self._save_to_cache(data, ticker, period, interval, source)
            
            return data
            
        except Exception as e:
            logger.error(f"Failed to fetch data for {ticker}: {e}")
            return pd.DataFrame()
    
    def _fetch_yfinance(self, ticker: str, period: str, interval: str, **kwargs) -> pd.DataFrame:
        """Fetch data using yfinance"""
        try:
            # Add retry logic for yfinance
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    data = yf.download(ticker, period=period, interval=interval, 
                                     progress=False, **kwargs)
                    if not data.empty:
                        # Standardize column names
                        if isinstance(data.columns, pd.MultiIndex):
                            data.columns = data.columns.droplevel(1)
                        data.columns = [col.lower().replace(' ', '_') for col in data.columns]
                        return data
                except Exception as e:
                    if attempt < max_retries - 1:
                        logger.warning(f"Attempt {attempt + 1} failed for {ticker}, retrying...")
                        time.sleep(2 ** attempt)  # Exponential backoff
                    else:
                        raise e
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"yfinance fetch failed for {ticker}: {e}")
            return pd.DataFrame()
    
    def _fetch_polygon(self, ticker: str, period: str, interval: str, 
                      api_key: str = 'f3IuARigWynd91CpLHrV9ip5XuB1iqa4', **kwargs) -> pd.DataFrame:
        """
        Fetch data using Polygon API with minute-level granularity support.
        
        Args:
            ticker: Stock ticker symbol
            period: Time period (e.g., '1y', '5y', 'max')
            interval: Data interval ('1m', '5m', '15m', '1h', '1d')
            api_key: Polygon API key
        """
        import requests
        from datetime import datetime, timedelta
        
        try:
            # Parse period to get date range
            end_date = datetime.now()
            
            # Convert period to start date
            if period == 'max':
                start_date = datetime(2000, 1, 1)  # Polygon has data from ~2003
            elif period.endswith('y'):
                years = int(period[:-1])
                start_date = end_date - timedelta(days=years*365)
            elif period.endswith('mo'):
                months = int(period[:-2])
                start_date = end_date - timedelta(days=months*30)
            elif period.endswith('d'):
                days = int(period[:-1])
                start_date = end_date - timedelta(days=days)
            else:
                start_date = end_date - timedelta(days=365)  # Default 1 year
            
            # Parse interval for Polygon multiplier and timespan
            interval_map = {
                '1m': (1, 'minute'),
                '5m': (5, 'minute'),
                '15m': (15, 'minute'),
                '30m': (30, 'minute'),
                '1h': (1, 'hour'),
                '1d': (1, 'day'),
            }
            
            multiplier, timespan = interval_map.get(interval, (1, 'day'))
            
            # Format dates for Polygon API
            from_date = start_date.strftime('%Y-%m-%d')
            to_date = end_date.strftime('%Y-%m-%d')
            
            # Construct Polygon API URL
            url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/{multiplier}/{timespan}/{from_date}/{to_date}"
            params = {
                'apiKey': api_key,
                'adjusted': 'true',
                'sort': 'asc',
                'limit': 50000  # Max limit per request
            }
            
            logger.info(f"Fetching {ticker} from Polygon: {from_date} to {to_date}, {interval}")
            
            all_results = []
            
            # Handle pagination for large datasets
            while True:
                response = requests.get(url, params=params)
                
                if response.status_code != 200:
                    logger.error(f"Polygon API error: {response.status_code} - {response.text}")
                    return pd.DataFrame()
                
                data = response.json()
                
                if data.get('status') != 'OK' or 'results' not in data:
                    logger.warning(f"No data from Polygon for {ticker}")
                    break
                
                all_results.extend(data['results'])
                
                # Check if there's more data (pagination)
                if 'next_url' in data:
                    url = data['next_url']
                    params = {'apiKey': api_key}  # API key still needed for next page
                else:
                    break
            
            if not all_results:
                logger.warning(f"No results from Polygon for {ticker}")
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(all_results)
            
            # Rename columns to match our standard
            column_map = {
                'o': 'open',
                'h': 'high',
                'l': 'low',
                'c': 'close',
                'v': 'volume',
                't': 'timestamp',
                'vw': 'vwap',
                'n': 'transactions'
            }
            df.rename(columns=column_map, inplace=True)
            
            # Convert timestamp to datetime index
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Keep only OHLCV columns
            df = df[['open', 'high', 'low', 'close', 'volume']]
            
            logger.info(f"Fetched {len(df)} {interval} bars from Polygon for {ticker}")
            return df
            
        except Exception as e:
            logger.error(f"Polygon fetch failed for {ticker}: {e}")
            return pd.DataFrame()
    
    def _validate_and_clean_data(self, data: pd.DataFrame, ticker: str) -> pd.DataFrame:
        """Validate and clean the fetched data"""
        if data.empty:
            return data
        
        try:
            # Ensure we have the required columns
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            missing_cols = [col for col in required_cols if col not in data.columns]
            
            if missing_cols:
                logger.warning(f"Missing columns for {ticker}: {missing_cols}")
                return pd.DataFrame()
            
            # Remove rows with all NaN values
            data = data.dropna(how='all')
            
            # Forward fill missing values (conservative approach)
            data = data.fillna(method='ffill')
            
            # Ensure positive prices
            price_cols = ['open', 'high', 'low', 'close']
            for col in price_cols:
                if col in data.columns:
                    data = data[data[col] > 0]
            
            # Ensure volume is non-negative
            if 'volume' in data.columns:
                data = data[data['volume'] >= 0]
            
            # Sort by index
            data = data.sort_index()
            
            logger.info(f"Cleaned data for {ticker}: {len(data)} rows, "
                       f"date range: {data.index.min()} to {data.index.max()}")
            
            return data
            
        except Exception as e:
            logger.error(f"Data validation failed for {ticker}: {e}")
            return pd.DataFrame()
    
    def _get_cache_filename(self, ticker: str, period: str, interval: str, source: str) -> Path:
        """Generate cache filename"""
        clean_ticker = ticker.replace(':', '_').replace('/', '_')
        filename = f"{clean_ticker}_{period}_{interval}_{source}.csv"
        return self.data_dir / filename
    
    def _load_from_cache(self, ticker: str, period: str, interval: str, source: str) -> Optional[pd.DataFrame]:
        """Load data from cache if available and fresh"""
        try:
            cache_file = self._get_cache_filename(ticker, period, interval, source)
            
            if not cache_file.exists():
                return None
            
            # Check if cache is fresh
            file_age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
            if file_age_hours > self.cache_expiry_hours:
                logger.info(f"Cache expired for {ticker} ({file_age_hours:.1f}h old)")
                return None
            
            # Load cached data
            data = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return data
            
        except Exception as e:
            logger.warning(f"Failed to load cache for {ticker}: {e}")
            return None
    
    def _save_to_cache(self, data: pd.DataFrame, ticker: str, period: str, interval: str, source: str):
        """Save data to cache"""
        try:
            cache_file = self._get_cache_filename(ticker, period, interval, source)
            data.to_csv(cache_file)
            logger.info(f"Cached data for {ticker}")
        except Exception as e:
            logger.warning(f"Failed to cache data for {ticker}: {e}")
    
    def download_multi_tickers(self, 
                              tickers: List[str], 
                              period: str = '2y',
                              interval: str = '1d',
                              source: str = 'yfinance',
                              num_processes: int = 4,
                              **kwargs) -> Dict[str, pd.DataFrame]:
        """
        Download data for multiple tickers in parallel
        
        Args:
            tickers: List of ticker symbols
            period: Time period for all tickers
            interval: Data interval for all tickers
            source: Data source for all tickers
            num_processes: Number of parallel processes
            **kwargs: Additional parameters passed to fetch_ticker_data
            
        Returns:
            Dictionary mapping ticker to DataFrame
        """
        logger.info(f"Starting multi-ticker download for {len(tickers)} tickers using {num_processes} processes")
        
        # Use multiprocessing for parallel downloads
        with mp.Pool(num_processes) as pool:
            # Create partial function with fixed parameters
            fetch_func = partial(
                self.fetch_ticker_data,
                period=period,
                interval=interval,
                source=source,
                **kwargs
            )
            
            # Map tickers to the function
            start_time = time.time()
            data_list = pool.map(fetch_func, tickers)
            end_time = time.time()
        
        # Create dictionary
        data_dict = dict(zip(tickers, data_list))
        
        # Log results
        successful_downloads = sum(1 for df in data_dict.values() if not df.empty)
        failed_downloads = len(tickers) - successful_downloads
        
        logger.info(f"Multi-ticker download completed in {end_time - start_time:.2f} seconds")
        logger.info(f"Successful: {successful_downloads}, Failed: {failed_downloads}")
        
        # Log failed downloads
        failed_tickers = [ticker for ticker, df in data_dict.items() if df.empty]
        if failed_tickers:
            logger.warning(f"Failed to download: {failed_tickers}")
        
        return data_dict
    
    def get_ticker_info(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, Dict]:
        """Get summary information for each ticker"""
        info = {}
        
        for ticker, data in data_dict.items():
            if data.empty:
                info[ticker] = {"status": "failed", "records": 0}
                continue
            
            try:
                # Calculate basic statistics
                latest_price = data['close'].iloc[-1]
                returns = data['close'].pct_change().dropna()
                volatility = returns.std() * np.sqrt(252)  # Annualized volatility
                
                info[ticker] = {
                    "status": "success",
                    "records": len(data),
                    "date_range": f"{data.index.min().date()} to {data.index.max().date()}",
                    "latest_price": round(latest_price, 2),
                    "annualized_volatility": round(volatility * 100, 2),  # As percentage
                    "total_return": round((data['close'].iloc[-1] / data['close'].iloc[0] - 1) * 100, 2)
                }
            except Exception as e:
                logger.warning(f"Failed to calculate info for {ticker}: {e}")
                info[ticker] = {"status": "partial", "records": len(data)}
        
        return info
    
    def clear_cache(self, ticker: Optional[str] = None):
        """Clear cache for specific ticker or all tickers"""
        try:
            if ticker:
                # Clear cache for specific ticker
                pattern = f"{ticker.replace(':', '_').replace('/', '_')}_*"
                for cache_file in self.data_dir.glob(pattern):
                    cache_file.unlink()
                    logger.info(f"Cleared cache for {ticker}")
            else:
                # Clear all cache
                for cache_file in self.data_dir.glob("*.csv"):
                    cache_file.unlink()
                logger.info("Cleared all cache")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")

# Convenience functions for easy usage
def download_tickers(tickers: Union[str, List[str]], 
                    period: str = '2y',
                    interval: str = '1d',
                    source: str = 'yfinance',
                    num_processes: int = 4,
                    data_dir: str = "./data",
                    use_cache: bool = True) -> Dict[str, pd.DataFrame]:
    """
    Convenience function to download multiple tickers
    
    Args:
        tickers: Single ticker or list of tickers
        period: Time period ('1y', '2y', '5y', etc.)
        interval: Data interval ('1d', '1h', etc.)
        source: Data source ('yfinance', 'polygon')
        num_processes: Number of parallel processes
        data_dir: Directory for caching data
        use_cache: Whether to use caching
        
    Returns:
        Dictionary mapping ticker to DataFrame
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    
    downloader = MultiTickerDownloader(data_dir=data_dir, cache_enabled=use_cache)
    return downloader.download_multi_tickers(
        tickers=tickers,
        period=period,
        interval=interval,
        source=source,
        num_processes=num_processes
    )

# Test function
def test_multi_ticker_download():
    """Test function for multi-ticker download"""
    test_tickers = ['AAPL', 'MSFT', 'SPY', 'BTC-USD']
    
    logger.info("Testing multi-ticker download...")
    downloader = MultiTickerDownloader()
    
    # Download data
    data_dict = downloader.download_multi_tickers(test_tickers, period='1y')
    
    # Get info
    info = downloader.get_ticker_info(data_dict)
    
    # Print results
    print("\n" + "="*80)
    print("MULTI-TICKER DOWNLOAD TEST RESULTS")
    print("="*80)
    
    for ticker, ticker_info in info.items():
        print(f"\n{ticker}:")
        for key, value in ticker_info.items():
            print(f"  {key}: {value}")
    
    return data_dict

if __name__ == "__main__":
    test_multi_ticker_download()