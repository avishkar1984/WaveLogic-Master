"""
Fractal Analysis Module - Advanced Flow Implementation
=========================================================

Implements fractal theory for market prediction, identifying self-similar
patterns across different time scales. This is a key component of the advanced
approach to finding repeating patterns that predict future movement.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from scipy.spatial.distance import euclidean
from scipy.stats import linregress
import warnings
warnings.filterwarnings('ignore')


@dataclass 
class FractalPattern:
    """Represents a fractal pattern in market data"""
    scale: float
    dimension: float
    location: int
    pattern_type: str
    self_similarity: float
    predictive_value: float
    next_occurrence: Optional[int]


class FractalAnalysis:
    """
    Fractal analysis for market prediction.
    
    Identifies self-similar patterns across scales and uses them
    to predict future price movements based on fractal geometry.
    """
    
    def __init__(self,
                 min_scale: int = 5,
                 max_scale: int = 500,
                 similarity_threshold: float = 0.85):
        """
        Initialize fractal analysis system.
        
        Args:
            min_scale: Minimum scale for pattern detection
            max_scale: Maximum scale for pattern detection  
            similarity_threshold: Threshold for self-similarity
        """
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.similarity_threshold = similarity_threshold
        
        # Fractal pattern library
        self.pattern_library = []
        self.fractal_dimensions = {}
        
        # Analysis parameters
        self.box_sizes = np.logspace(0, 3, 20).astype(int)
        self.hurst_windows = [10, 20, 50, 100, 200]
        
    def analyze_fractals(self, data: pd.DataFrame) -> Dict:
        """
        Comprehensive fractal analysis of market data.
        
        Args:
            data: DataFrame with OHLC data
            
        Returns:
            Complete fractal analysis results
        """
        
        # Handle both uppercase and lowercase column names
        close_col = 'Close' if 'Close' in data.columns else 'close'
        prices = data[close_col].values
        
        results = {
            'fractal_dimension': self.calculate_fractal_dimension(prices),
            'hurst_exponent': self.calculate_hurst_exponent(prices),
            'fractal_patterns': self.identify_fractal_patterns(data),
            'self_similarity_map': self.create_self_similarity_map(prices),
            'fractal_levels': self.identify_fractal_levels(data),
            'prediction': self.fractal_prediction(prices)
        }
        
        return results
    
    def calculate_fractal_dimension(self, prices: np.ndarray) -> Dict:
        """
        Calculate fractal dimension using box-counting method.
        
        Fractal dimension indicates market complexity:
        - D < 1.5: Trending market
        - D ≈ 1.5: Random walk
        - D > 1.5: Mean-reverting market
        """
        
        # Normalize prices
        normalized = (prices - np.min(prices)) / (np.max(prices) - np.min(prices) + 1e-10)
        
        # Box counting
        counts = []
        sizes = []
        
        for box_size in self.box_sizes:
            if box_size >= len(normalized):
                continue
            
            # Count boxes needed to cover the curve
            n_boxes = 0
            for i in range(0, len(normalized) - box_size, box_size):
                segment = normalized[i:i+box_size]
                # Vertical range in this segment
                range_height = np.max(segment) - np.min(segment)
                # Number of boxes needed vertically
                n_boxes += max(1, int(np.ceil(range_height * len(normalized) / box_size)))
            
            if n_boxes > 0:
                counts.append(n_boxes)
                sizes.append(box_size)
        
        # Calculate dimension from log-log slope
        if len(counts) > 2:
            log_sizes = np.log(sizes)
            log_counts = np.log(counts)
            slope, intercept, r_value, _, _ = linregress(log_sizes, log_counts)
            dimension = -slope
        else:
            dimension = 1.5  # Default to random walk
        
        return {
            'dimension': dimension,
            'interpretation': self._interpret_dimension(dimension),
            'r_squared': r_value ** 2 if len(counts) > 2 else 0,
            'confidence': min(0.95, abs(r_value)) if len(counts) > 2 else 0.5
        }
    
    def _interpret_dimension(self, dimension: float) -> str:
        """Interpret fractal dimension value"""
        
        if dimension < 1.3:
            return "strong_trend"
        elif dimension < 1.45:
            return "trending"
        elif dimension < 1.55:
            return "random_walk"
        elif dimension < 1.7:
            return "mean_reverting"
        else:
            return "highly_complex"
    
    def calculate_hurst_exponent(self, prices: np.ndarray) -> Dict:
        """
        Calculate Hurst exponent to measure long-term memory.
        
        H < 0.5: Mean-reverting
        H = 0.5: Random walk
        H > 0.5: Trending/persistent
        """
        
        hurst_values = []
        
        for window in self.hurst_windows:
            if window >= len(prices) // 2:
                continue
            
            # R/S analysis
            rs_values = []
            
            for start in range(0, len(prices) - window, window // 2):
                segment = prices[start:start+window]
                
                # Calculate mean-adjusted series
                mean = np.mean(segment)
                adjusted = segment - mean
                cumsum = np.cumsum(adjusted)
                
                # Range
                R = np.max(cumsum) - np.min(cumsum)
                
                # Standard deviation
                S = np.std(segment)
                
                if S > 0:
                    rs_values.append(R / S)
            
            if rs_values:
                hurst_values.append(np.mean(rs_values))
        
        # Calculate Hurst exponent from R/S scaling
        if len(hurst_values) > 2:
            log_windows = np.log(self.hurst_windows[:len(hurst_values)])
            log_rs = np.log(hurst_values)
            slope, _, r_value, _, _ = linregress(log_windows, log_rs)
            hurst = slope
        else:
            hurst = 0.5
        
        return {
            'hurst_exponent': hurst,
            'memory_type': self._interpret_hurst(hurst),
            'persistence': max(0, (hurst - 0.5) * 2),  # 0 to 1 scale
            'confidence': min(0.95, abs(r_value)) if len(hurst_values) > 2 else 0.5
        }
    
    def _interpret_hurst(self, hurst: float) -> str:
        """Interpret Hurst exponent value"""
        
        if hurst < 0.4:
            return "strong_mean_reversion"
        elif hurst < 0.5:
            return "mean_reverting"
        elif hurst < 0.6:
            return "random_walk"
        elif hurst < 0.7:
            return "trending"
        else:
            return "strong_persistence"
    
    def identify_fractal_patterns(self, data: pd.DataFrame) -> List[FractalPattern]:
        """
        Identify fractal patterns in the data.
        
        Looks for self-similar patterns at different scales.
        """
        
        patterns = []
        # Handle both uppercase and lowercase column names
        close_col = 'Close' if 'Close' in data.columns else 'close'
        prices = data[close_col].values
        # Handle both uppercase and lowercase column names
        high_col = 'High' if 'High' in data.columns else 'high'
        highs = data[high_col].values
        low_col = 'Low' if 'Low' in data.columns else 'low'
        lows = data[low_col].values
        
        # 1. Williams Fractal patterns
        williams_patterns = self._find_williams_fractals(highs, lows)
        patterns.extend(williams_patterns)
        
        # 2. Self-similar price patterns
        similar_patterns = self._find_self_similar_patterns(prices)
        patterns.extend(similar_patterns)
        
        # 3. Fractal breakout patterns
        breakout_patterns = self._find_fractal_breakouts(data)
        patterns.extend(breakout_patterns)
        
        # Sort by predictive value
        patterns.sort(key=lambda x: x.predictive_value, reverse=True)
        
        return patterns[:20]  # Top 20 patterns
    
    def _find_williams_fractals(self, highs: np.ndarray, 
                               lows: np.ndarray) -> List[FractalPattern]:
        """Find Williams fractal patterns (5-bar reversals)"""
        
        patterns = []
        window = 5
        
        for i in range(2, len(highs) - 2):
            # Bullish fractal (low point)
            if (lows[i] < lows[i-1] and lows[i] < lows[i-2] and
                lows[i] < lows[i+1] and lows[i] < lows[i+2]):
                
                pattern = FractalPattern(
                    scale=window,
                    dimension=1.5,  # Standard fractal dimension
                    location=i,
                    pattern_type='williams_bullish',
                    self_similarity=0.9,
                    predictive_value=0.7,
                    next_occurrence=None
                )
                patterns.append(pattern)
            
            # Bearish fractal (high point)
            if (highs[i] > highs[i-1] and highs[i] > highs[i-2] and
                highs[i] > highs[i+1] and highs[i] > highs[i+2]):
                
                pattern = FractalPattern(
                    scale=window,
                    dimension=1.5,
                    location=i,
                    pattern_type='williams_bearish',
                    self_similarity=0.9,
                    predictive_value=0.7,
                    next_occurrence=None
                )
                patterns.append(pattern)
        
        return patterns
    
    def _find_self_similar_patterns(self, prices: np.ndarray) -> List[FractalPattern]:
        """Find self-similar patterns at different scales"""
        
        patterns = []
        
        # Search at different scales
        for scale in range(self.min_scale, min(self.max_scale, len(prices) // 4)):
            # Extract pattern at this scale
            for i in range(len(prices) - scale * 2):
                pattern1 = prices[i:i+scale]
                
                # Normalize pattern
                pattern1_norm = (pattern1 - np.mean(pattern1)) / (np.std(pattern1) + 1e-10)
                
                # Search for similar patterns
                for j in range(i + scale, len(prices) - scale):
                    pattern2 = prices[j:j+scale]
                    pattern2_norm = (pattern2 - np.mean(pattern2)) / (np.std(pattern2) + 1e-10)
                    
                    # Calculate similarity
                    similarity = 1 - np.mean(np.abs(pattern1_norm - pattern2_norm))
                    
                    if similarity > self.similarity_threshold:
                        # Check what happens after pattern2
                        if j + scale < len(prices) - 10:
                            future_move = (prices[j+scale+10] - prices[j+scale]) / prices[j+scale]
                            
                            pattern = FractalPattern(
                                scale=scale,
                                dimension=self._estimate_local_dimension(pattern1),
                                location=i,
                                pattern_type='self_similar',
                                self_similarity=similarity,
                                predictive_value=similarity * abs(future_move),
                                next_occurrence=j
                            )
                            patterns.append(pattern)
                            break  # Found match, move to next pattern
        
        return patterns
    
    def _estimate_local_dimension(self, segment: np.ndarray) -> float:
        """Estimate fractal dimension of a price segment"""
        
        if len(segment) < 10:
            return 1.5
        
        # Simplified box counting for segment
        normalized = (segment - np.min(segment)) / (np.max(segment) - np.min(segment) + 1e-10)
        
        # Use 3 box sizes
        box_sizes = [2, 4, 8]
        counts = []
        
        for box_size in box_sizes:
            if box_size >= len(normalized):
                continue
            
            n_boxes = 0
            for i in range(0, len(normalized) - box_size, box_size):
                seg = normalized[i:i+box_size]
                range_height = np.max(seg) - np.min(seg)
                n_boxes += max(1, int(np.ceil(range_height * len(normalized) / box_size)))
            
            if n_boxes > 0:
                counts.append(n_boxes)
        
        if len(counts) >= 2:
            # Estimate dimension from counts
            dimension = 1 + np.log(counts[-1] / counts[0]) / np.log(box_sizes[-1] / box_sizes[0])
            return min(2.0, max(1.0, dimension))
        
        return 1.5
    
    def _find_fractal_breakouts(self, data: pd.DataFrame) -> List[FractalPattern]:
        """Find fractal breakout patterns"""
        
        patterns = []
        # Handle both uppercase and lowercase column names
        close_col = 'Close' if 'Close' in data.columns else 'close'
        prices = data[close_col].values
        # Handle both uppercase and lowercase column names
        high_col = 'High' if 'High' in data.columns else 'high'
        highs = data[high_col].values
        low_col = 'Low' if 'Low' in data.columns else 'low'
        lows = data[low_col].values
        
        # Look for breakouts from fractal levels
        lookback = 20
        
        for i in range(lookback, len(prices) - 5):
            # Recent high/low
            recent_high = np.max(highs[i-lookback:i])
            recent_low = np.min(lows[i-lookback:i])
            
            # Check for breakout
            if prices[i] > recent_high * 1.01:  # Bullish breakout
                # Measure continuation
                if i + 5 < len(prices):
                    continuation = (prices[i+5] - prices[i]) / prices[i]
                    
                    if continuation > 0:
                        pattern = FractalPattern(
                            scale=lookback,
                            dimension=1.4,  # Trending dimension
                            location=i,
                            pattern_type='fractal_breakout_up',
                            self_similarity=0.8,
                            predictive_value=min(0.9, abs(continuation) * 10),
                            next_occurrence=None
                        )
                        patterns.append(pattern)
            
            elif prices[i] < recent_low * 0.99:  # Bearish breakout
                # Measure continuation
                if i + 5 < len(prices):
                    continuation = (prices[i+5] - prices[i]) / prices[i]
                    
                    if continuation < 0:
                        pattern = FractalPattern(
                            scale=lookback,
                            dimension=1.4,
                            location=i,
                            pattern_type='fractal_breakout_down',
                            self_similarity=0.8,
                            predictive_value=min(0.9, abs(continuation) * 10),
                            next_occurrence=None
                        )
                        patterns.append(pattern)
        
        return patterns
    
    def create_self_similarity_map(self, prices: np.ndarray) -> Dict:
        """
        Create a map of self-similarity across different scales.
        
        This reveals the fractal structure of the market.
        """
        
        scales = [5, 10, 20, 50, 100]
        similarity_map = {}
        
        for scale in scales:
            if scale >= len(prices) // 2:
                continue
            
            similarities = []
            
            # Compare segments at this scale
            for i in range(0, len(prices) - scale * 2, scale // 2):
                segment1 = prices[i:i+scale]
                segment2 = prices[i+scale:i+scale*2]
                
                # Normalize
                seg1_norm = (segment1 - np.mean(segment1)) / (np.std(segment1) + 1e-10)
                seg2_norm = (segment2 - np.mean(segment2)) / (np.std(segment2) + 1e-10)
                
                # Similarity
                similarity = 1 - np.mean(np.abs(seg1_norm - seg2_norm))
                similarities.append(similarity)
            
            similarity_map[f'scale_{scale}'] = {
                'mean_similarity': np.mean(similarities),
                'max_similarity': np.max(similarities),
                'min_similarity': np.min(similarities),
                'volatility': np.std(similarities)
            }
        
        return similarity_map
    
    def identify_fractal_levels(self, data: pd.DataFrame) -> Dict:
        """
        Identify key fractal levels (support/resistance).
        
        These are price levels that appear significant at multiple scales.
        """
        
        # Handle both uppercase and lowercase column names
        close_col = 'Close' if 'Close' in data.columns else 'close'
        prices = data[close_col].values
        # Handle both uppercase and lowercase column names
        high_col = 'High' if 'High' in data.columns else 'high'
        highs = data[high_col].values
        low_col = 'Low' if 'Low' in data.columns else 'low'
        lows = data[low_col].values
        
        levels = {
            'resistance': [],
            'support': [],
            'pivot': []
        }
        
        # Find levels at different scales
        scales = [5, 10, 20, 50]
        
        for scale in scales:
            if scale >= len(prices) // 2:
                continue
            
            # Find local extrema
            for i in range(scale, len(prices) - scale):
                # Local high
                if highs[i] == np.max(highs[i-scale:i+scale+1]):
                    levels['resistance'].append({
                        'price': highs[i],
                        'location': i,
                        'scale': scale,
                        'strength': scale / max(scales)
                    })
                
                # Local low
                if lows[i] == np.min(lows[i-scale:i+scale+1]):
                    levels['support'].append({
                        'price': lows[i],
                        'location': i,
                        'scale': scale,
                        'strength': scale / max(scales)
                    })
        
        # Cluster nearby levels
        levels['resistance'] = self._cluster_levels(levels['resistance'])
        levels['support'] = self._cluster_levels(levels['support'])
        
        # Identify pivot levels (both support and resistance)
        all_levels = levels['resistance'] + levels['support']
        levels['pivot'] = self._find_pivot_levels(all_levels, prices)
        
        return levels
    
    def _cluster_levels(self, levels: List[Dict], threshold: float = 0.02) -> List[Dict]:
        """Cluster nearby price levels"""
        
        if not levels:
            return []
        
        # Sort by price
        levels.sort(key=lambda x: x['price'])
        
        clustered = []
        current_cluster = [levels[0]]
        
        for level in levels[1:]:
            if abs(level['price'] - current_cluster[-1]['price']) / current_cluster[-1]['price'] < threshold:
                current_cluster.append(level)
            else:
                # Process current cluster
                if current_cluster:
                    clustered.append({
                        'price': np.mean([l['price'] for l in current_cluster]),
                        'strength': sum(l['strength'] for l in current_cluster),
                        'occurrences': len(current_cluster),
                        'scales': list(set(l['scale'] for l in current_cluster))
                    })
                current_cluster = [level]
        
        # Process last cluster
        if current_cluster:
            clustered.append({
                'price': np.mean([l['price'] for l in current_cluster]),
                'strength': sum(l['strength'] for l in current_cluster),
                'occurrences': len(current_cluster),
                'scales': list(set(l['scale'] for l in current_cluster))
            })
        
        # Sort by strength
        clustered.sort(key=lambda x: x['strength'], reverse=True)
        
        return clustered[:10]  # Top 10 levels
    
    def _find_pivot_levels(self, all_levels: List[Dict], prices: np.ndarray) -> List[Dict]:
        """Find levels that act as both support and resistance"""
        
        pivots = []
        
        # Group levels by price
        price_groups = {}
        
        for level in all_levels:
            price_key = round(level['price'], 2)
            if price_key not in price_groups:
                price_groups[price_key] = []
            price_groups[price_key].append(level)
        
        # Find prices that appear multiple times
        for price, group in price_groups.items():
            if len(group) >= 3:  # Appears at least 3 times
                pivots.append({
                    'price': price,
                    'strength': sum(l['strength'] for l in group),
                    'frequency': len(group)
                })
        
        # Sort by strength
        pivots.sort(key=lambda x: x['strength'], reverse=True)
        
        return pivots[:5]  # Top 5 pivot levels
    
    def fractal_prediction(self, prices: np.ndarray) -> Dict:
        """
        Make predictions based on fractal analysis.
        
        Uses fractal patterns and self-similarity to predict future movement.
        """
        
        # Find current pattern
        lookback = min(50, len(prices) // 4)
        current_pattern = prices[-lookback:]
        
        # Normalize
        current_norm = (current_pattern - np.mean(current_pattern)) / (np.std(current_pattern) + 1e-10)
        
        # Search for similar historical patterns
        matches = []
        
        for i in range(lookback, len(prices) - lookback - 20):
            historical = prices[i-lookback:i]
            historical_norm = (historical - np.mean(historical)) / (np.std(historical) + 1e-10)
            
            # Similarity
            similarity = 1 - np.mean(np.abs(current_norm - historical_norm))
            
            if similarity > self.similarity_threshold:
                # What happened after this pattern?
                future = prices[i:i+20]
                future_return = (future[-1] - future[0]) / future[0]
                
                matches.append({
                    'similarity': similarity,
                    'future_return': future_return,
                    'future_path': future,
                    'location': i
                })
        
        if matches:
            # Weight by similarity
            weights = [m['similarity'] for m in matches]
            weights = np.array(weights) / np.sum(weights)
            
            # Weighted prediction
            predicted_return = np.sum([m['future_return'] * w 
                                      for m, w in zip(matches, weights)])
            
            # Confidence based on number and quality of matches
            confidence = min(0.95, np.mean([m['similarity'] for m in matches]) * 
                           min(1.0, len(matches) / 5))
            
            # Generate predicted path
            predicted_paths = [m['future_path'] for m in matches]
            weighted_path = np.average(predicted_paths, axis=0, weights=weights)
            
            # Scale to current price level
            scale_factor = prices[-1] / weighted_path[0]
            predicted_path = weighted_path * scale_factor
            
            return {
                'predicted_return': predicted_return,
                'confidence': confidence,
                'predicted_path': predicted_path,
                'n_matches': len(matches),
                'best_match_similarity': max(m['similarity'] for m in matches),
                'direction': 'bullish' if predicted_return > 0 else 'bearish'
            }
        
        return {
            'predicted_return': 0,
            'confidence': 0,
            'predicted_path': np.array([prices[-1]] * 20),
            'n_matches': 0,
            'best_match_similarity': 0,
            'direction': 'neutral'
        }
    
    def calculate_multifractal_spectrum(self, prices: np.ndarray) -> Dict:
        """
        Calculate multifractal spectrum for deeper market analysis.
        
        Markets often exhibit multifractal behavior with different
        scaling properties for different magnitudes of price changes.
        """
        
        q_values = np.linspace(-5, 5, 21)
        tau_q = []
        
        for q in q_values:
            # Calculate partition function
            scales = [5, 10, 20, 40]
            Z_q = []
            
            for scale in scales:
                if scale >= len(prices) // 2:
                    continue
                
                partition_sum = 0
                for i in range(0, len(prices) - scale, scale):
                    segment = prices[i:i+scale]
                    if len(segment) > 0:
                        # Normalized measure
                        measure = np.abs(segment[-1] - segment[0]) / (np.sum(np.abs(np.diff(prices))) + 1e-10)
                        if measure > 0:
                            partition_sum += measure ** q
                
                if partition_sum > 0:
                    Z_q.append(partition_sum)
            
            if len(Z_q) >= 2:
                # Calculate tau(q) from scaling
                log_scales = np.log(scales[:len(Z_q)])
                log_Z = np.log(Z_q)
                slope, _, _, _, _ = linregress(log_scales, log_Z)
                tau_q.append(slope)
            else:
                tau_q.append(0)
        
        # Calculate f(alpha) spectrum
        if len(tau_q) > 2:
            h_q = np.gradient(tau_q) / np.gradient(q_values)
            alpha = h_q
            f_alpha = q_values * alpha - tau_q
            
            return {
                'q_values': q_values,
                'tau_q': tau_q,
                'alpha': alpha,
                'f_alpha': f_alpha,
                'width': np.max(alpha) - np.min(alpha),  # Multifractal width
                'asymmetry': (np.max(alpha) + np.min(alpha)) / 2 - alpha[len(alpha)//2]
            }
        
        return {
            'q_values': q_values,
            'tau_q': tau_q,
            'alpha': None,
            'f_alpha': None,
            'width': 0,
            'asymmetry': 0
        }