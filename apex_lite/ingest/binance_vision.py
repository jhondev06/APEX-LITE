"""Binance Vision data downloader for APEX-Lite"""

import os
import requests
import zipfile
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple
import time
from urllib.parse import urljoin

from ..utils import setup_logger, Config
from ..utils.data_utils import validate_data, clean_data, save_data_report


class BinanceVisionDownloader:
    """Download historical data from Binance Vision"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = setup_logger(__name__)
        self.base_url = config.data.binance_vision_url
        self.raw_data_dir = Path(config.data.data_path) / "raw"
        self.processed_data_dir = Path(config.data.data_path) / "processed"
        
        # Create directories
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests
    
    def _rate_limit(self):
        """Implement rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            time.sleep(self.min_request_interval - time_since_last)
        
        self.last_request_time = time.time()
    
    def _build_url(self, symbol: str, date: str, data_type: str = 'klines', 
                   interval: str = '1m', market: str = 'spot') -> str:
        """Build download URL for Binance Vision
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            date: Date in YYYY-MM-DD format
            data_type: 'klines' or 'trades'
            interval: Timeframe (1m, 5m, 1h, etc.)
            market: 'spot', 'futures', etc.
        
        Returns:
            Download URL
        """
        # Binance Vision URL structure:
        # https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1m/BTCUSDT-1m-2023-01-01.zip
        
        filename = f"{symbol}-{interval}-{date}.zip"
        url_path = f"data/{market}/daily/{data_type}/{symbol}/{interval}/{filename}"
        
        return urljoin(self.base_url, url_path)
    
    def _download_file(self, url: str, local_path: Path) -> bool:
        """Download a single file
        
        Args:
            url: Download URL
            local_path: Local file path
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self._rate_limit()
            
            self.logger.info(f"Downloading: {url}")
            
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            # Save file
            local_path.parent.mkdir(parents=True, exist_ok=True)
            with open(local_path, 'wb') as f:
                f.write(response.content)
            
            self.logger.info(f"Downloaded: {local_path}")
            return True
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to download {url}: {e}")
            return False
    
    def _extract_zip(self, zip_path: Path, extract_dir: Path) -> Optional[Path]:
        """Extract ZIP file and return CSV path
        
        Args:
            zip_path: Path to ZIP file
            extract_dir: Directory to extract to
        
        Returns:
            Path to extracted CSV file or None if failed
        """
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            
            # Find CSV file
            csv_files = list(extract_dir.glob('*.csv'))
            if csv_files:
                return csv_files[0]
            else:
                self.logger.error(f"No CSV file found in {zip_path}")
                return None
                
        except zipfile.BadZipFile as e:
            self.logger.error(f"Failed to extract {zip_path}: {e}")
            return None
    
    def _parse_klines_csv(self, csv_path: Path) -> pd.DataFrame:
        """Parse Binance klines CSV file
        
        Args:
            csv_path: Path to CSV file
        
        Returns:
            DataFrame with OHLCV data
        """
        # Binance klines CSV columns:
        # 0: Open time, 1: Open, 2: High, 3: Low, 4: Close, 5: Volume,
        # 6: Close time, 7: Quote asset volume, 8: Number of trades,
        # 9: Taker buy base asset volume, 10: Taker buy quote asset volume, 11: Ignore
        
        columns = [
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades_count',
            'taker_buy_volume', 'taker_buy_quote_volume', 'ignore'
        ]
        
        df = pd.read_csv(csv_path, names=columns)
        
        # Convert timestamps
        df['timestamp'] = pd.to_datetime(df['open_time'], unit='ms')
        
        # Select and rename OHLCV columns
        ohlcv_df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume', 'trades_count']].copy()
        ohlcv_df = ohlcv_df.rename(columns={
            'trades_count': 'count'
        })
        
        # Convert to numeric
        numeric_cols = ['open', 'high', 'low', 'close', 'volume', 'count']
        for col in numeric_cols:
            ohlcv_df[col] = pd.to_numeric(ohlcv_df[col], errors='coerce')
        
        # Set timestamp as index
        ohlcv_df.set_index('timestamp', inplace=True)
        ohlcv_df.sort_index(inplace=True)
        
        return ohlcv_df
    
    def download_symbol_data(self, symbol: str, start_date: str, end_date: str,
                           interval: str = '1m') -> pd.DataFrame:
        """Download data for a single symbol
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            interval: Timeframe (1m, 5m, 1h, etc.)
        
        Returns:
            Combined DataFrame with OHLCV data
        """
        self.logger.info(f"Downloading {symbol} data from {start_date} to {end_date}")
        
        # Generate date range
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        current_date = start_dt
        all_dataframes = []
        
        while current_date <= end_dt:
            date_str = current_date.strftime('%Y-%m-%d')
            
            # Build paths
            zip_filename = f"{symbol}-{interval}-{date_str}.zip"
            zip_path = self.raw_data_dir / symbol / zip_filename
            extract_dir = self.raw_data_dir / symbol / date_str
            
            # Download if not exists
            if not zip_path.exists():
                url = self._build_url(symbol, date_str, interval=interval)
                success = self._download_file(url, zip_path)
                
                if not success:
                    self.logger.warning(f"Skipping {date_str} for {symbol}")
                    current_date += timedelta(days=1)
                    continue
            
            # Extract and parse
            csv_path = self._extract_zip(zip_path, extract_dir)
            if csv_path:
                try:
                    df = self._parse_klines_csv(csv_path)
                    if not df.empty:
                        all_dataframes.append(df)
                        self.logger.info(f"Processed {len(df)} records for {date_str}")
                    
                    # Clean up CSV file
                    csv_path.unlink()
                    
                except Exception as e:
                    self.logger.error(f"Failed to parse {csv_path}: {e}")
            
            # Clean up extraction directory
            if extract_dir.exists():
                try:
                    extract_dir.rmdir()
                except OSError:
                    pass  # Directory not empty
            
            current_date += timedelta(days=1)
        
        # Combine all dataframes
        if all_dataframes:
            combined_df = pd.concat(all_dataframes, axis=0)
            combined_df.sort_index(inplace=True)
            
            # Remove duplicates
            combined_df = combined_df[~combined_df.index.duplicated(keep='first')]
            
            self.logger.info(f"Downloaded {len(combined_df)} total records for {symbol}")
            return combined_df
        else:
            self.logger.warning(f"No data downloaded for {symbol}")
            return pd.DataFrame()
    
    def download_multiple_symbols(self, symbols: List[str], start_date: str, 
                                end_date: str, interval: str = '1m') -> dict:
        """Download data for multiple symbols
        
        Args:
            symbols: List of trading symbols
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            interval: Timeframe
        
        Returns:
            Dictionary mapping symbol to DataFrame
        """
        results = {}
        
        for symbol in symbols:
            try:
                df = self.download_symbol_data(symbol, start_date, end_date, interval)
                if not df.empty:
                    results[symbol] = df
                else:
                    self.logger.warning(f"No data for {symbol}")
            
            except Exception as e:
                self.logger.error(f"Failed to download {symbol}: {e}")
        
        return results
    
    def save_processed_data(self, symbol: str, df: pd.DataFrame, 
                          validate: bool = True) -> bool:
        """Save processed data to parquet file
        
        Args:
            symbol: Trading symbol
            df: DataFrame to save
            validate: Whether to validate data quality
        
        Returns:
            True if successful
        """
        try:
            # Validate data if requested
            if validate:
                validation_result = validate_data(df, symbol)
                if validation_result.get('errors'):
                    self.logger.warning(f"Data validation issues for {symbol}: {validation_result}")
                
                # Clean data
                df_clean = clean_data(df)
                
                # Save validation report
                report_path = self.processed_data_dir / f"{symbol}_validation_report.json"
                save_data_report(validation_result, report_path)
            else:
                df_clean = df
            
            # Save to parquet
            output_path = self.processed_data_dir / f"{symbol}.parquet"
            df_clean.to_parquet(output_path, compression='snappy')
            
            self.logger.info(f"Saved {len(df_clean)} records to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save data for {symbol}: {e}")
            return False
    
    def get_available_data_range(self, symbol: str) -> Optional[Tuple[str, str]]:
        """Get available data range for a symbol
        
        Args:
            symbol: Trading symbol
        
        Returns:
            Tuple of (start_date, end_date) or None if no data
        """
        parquet_path = self.processed_data_dir / f"{symbol}.parquet"
        
        if not parquet_path.exists():
            return None
        
        try:
            # Read just the index to get date range
            df = pd.read_parquet(parquet_path, columns=[])
            
            start_date = df.index.min().strftime('%Y-%m-%d')
            end_date = df.index.max().strftime('%Y-%m-%d')
            
            return start_date, end_date
            
        except Exception as e:
            self.logger.error(f"Failed to get data range for {symbol}: {e}")
            return None
    
    def load_processed_data(self, symbol: str, start_date: Optional[str] = None,
                          end_date: Optional[str] = None) -> pd.DataFrame:
        """Load processed data from parquet file
        
        Args:
            symbol: Trading symbol
            start_date: Optional start date filter
            end_date: Optional end date filter
        
        Returns:
            DataFrame with OHLCV data
        """
        parquet_path = self.processed_data_dir / f"{symbol}.parquet"
        
        if not parquet_path.exists():
            self.logger.error(f"No processed data found for {symbol}")
            return pd.DataFrame()
        
        try:
            df = pd.read_parquet(parquet_path)
            
            # Apply date filters
            if start_date:
                start_dt = pd.to_datetime(start_date)
                df = df[df.index >= start_dt]
            
            if end_date:
                end_dt = pd.to_datetime(end_date)
                df = df[df.index <= end_dt]
            
            self.logger.info(f"Loaded {len(df)} records for {symbol}")
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to load data for {symbol}: {e}")
            return pd.DataFrame()