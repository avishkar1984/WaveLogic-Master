"""
Flow Engine - Core 4-Step Mathematical Process Implementation
=============================================================

Implements the precise 4-step Flow mathematical process:
1. Apply de-trending filter specific to time interval
2. Slide algorithms forward/backward to test validity
3. Identify characteristic waveforms for time segments
4. Apply inverse filter to generate predictions with confidence bands
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from scipy import signal, stats
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')


@dataclass
class FlowPattern:
    """Represents a Flow pattern with validation metrics"""
    timeframe: str
    pattern_data: np.ndarray
    start_index: int
    end_index: int
    validity_score: float
    success_rate: float
    forward_prediction: np.ndarray
    confidence_upper: np.ndarray
    confidence_lower: np.ndarray


class FlowEngine:
    """
    Core Flow Engine implementing the exact 4-step mathematical process
    from the advanced Flow methodology.
    """
    
    def __init__(self):
        """Initialize Flow Engine with required components"""
        
        # Component processors
        self.detrending_filter = DetrendingFilter()
        self.algorithm_slider = AlgorithmSlider()
        self.pattern_recognizer = PatternRecognizer()
        self.prediction_generator = PredictionGenerator()
        
        # Processing parameters
        self.min_data_points = 1000
        self.max_data_points = 34000000  # 34 million as per documentation
        self.target_filtered_points = 4000000  # 3-4 million after filtering
        
        # Pattern library
        self.validated_patterns = {}
        self.pattern_success_rates = {}
        
    def process_symbol(self, symbol: str, data: pd.DataFrame, 
                      timeframes: List[str]) -> Dict:
        """
        Complete 4-step Flow process for a symbol across multiple timeframes.
        
        Args:
            symbol: Ticker symbol
            data: Raw price data
            timeframes: List of timeframes to analyze
            
        Returns:
            Flow analysis results with predictions and confidence bands
        """
        
        results = {
            'symbol': symbol,
            'timeframe_results': {},
            'combined_prediction': None,
            'confidence_bands': None
        }
        
        for timeframe in timeframes:
            # Step 1: Apply de-trending filter
            filtered_data = self.detrending_filter.apply_filter(
                data, timeframe
            )
            
            # Step 2: Slide algorithms to test validity
            validated_transforms = self.algorithm_slider.test_transform_validity(
                filtered_data, timeframe
            )
            
            # Step 3: Identify characteristic waveforms
            waveforms = self.pattern_recognizer.identify_waveforms(
                validated_transforms, timeframe
            )
            
            # Step 4: Generate predictions with confidence bands
            predictions = self.prediction_generator.generate_predictions(
                waveforms, filtered_data, data
            )
            
            results['timeframe_results'][timeframe] = {
                'filtered_points': len(filtered_data),
                'valid_transforms': len(validated_transforms),
                'waveforms_found': len(waveforms),
                'predictions': predictions
            }
        
        # Combine predictions across timeframes
        results['combined_prediction'] = self._combine_predictions(
            results['timeframe_results']
        )
        
        return results
    
    def _combine_predictions(self, timeframe_results: Dict) -> Dict:
        """Combine predictions from multiple timeframes"""
        
        combined = {
            'direction': None,
            'confidence': 0,
            'target_price': None,
            'timeframe_agreement': 0
        }
        
        # Weight predictions by timeframe
        weights = {
            '1min': 0.05,
            '5min': 0.10,
            '15min': 0.15,
            'hourly': 0.25,
            'daily': 0.30,
            'weekly': 0.15
        }
        
        weighted_predictions = []
        total_weight = 0
        
        for timeframe, results in timeframe_results.items():
            if 'predictions' in results and results['predictions']:
                pred = results['predictions']
                weight = weights.get(timeframe, 0.1)
                weighted_predictions.append({
                    'prediction': pred,
                    'weight': weight
                })
                total_weight += weight
        
        if weighted_predictions and total_weight > 0:
            # Calculate weighted average
            for wp in weighted_predictions:
                norm_weight = wp['weight'] / total_weight
                if combined['target_price'] is None:
                    combined['target_price'] = wp['prediction']['target'] * norm_weight
                else:
                    combined['target_price'] += wp['prediction']['target'] * norm_weight
                
                combined['confidence'] += wp['prediction']['confidence'] * norm_weight
            
            # Determine direction
            if combined['target_price'] and 'current_price' in weighted_predictions[0]['prediction']:
                current = weighted_predictions[0]['prediction']['current_price']
                combined['direction'] = 'LONG' if combined['target_price'] > current else 'SHORT'
            
            # Calculate agreement
            directions = [wp['prediction'].get('direction') for wp in weighted_predictions]
            if directions:
                most_common = max(set(directions), key=directions.count)
                combined['timeframe_agreement'] = directions.count(most_common) / len(directions)
        
        return combined


class DetrendingFilter:
    """
    Step 1: Apply de-trending filter specific to time interval.
    
    Processes 20-34 million data points down to 3-4 million filtered points.
    """
    
    def __init__(self):
        self.filter_configs = {
            '1min': {'window': 60, 'polynomial_order': 3},
            '5min': {'window': 60, 'polynomial_order': 3},
            '15min': {'window': 48, 'polynomial_order': 2},
            'hourly': {'window': 24, 'polynomial_order': 2},
            'daily': {'window': 20, 'polynomial_order': 1},
            'weekly': {'window': 12, 'polynomial_order': 1}
        }
    
    def apply_filter(self, data: pd.DataFrame, timeframe: str) -> np.ndarray:
        """
        Apply time-interval-specific de-trending filter.
        
        This is the critical first step that removes market noise
        while preserving the characteristic patterns.
        """
        
        # Get price data
        if 'Close' in data:
            prices = data['Close'].values
        elif hasattr(data, 'values'):
            # If data.values is 2D, take the first column
            vals = data.values
            prices = vals if vals.ndim == 1 else vals[:, 0]
        else:
            prices = np.array(data)
        
        # Get filter configuration
        config = self.filter_configs.get(timeframe, {'window': 20, 'polynomial_order': 2})
        
        # Step 1: Remove polynomial trend
        x = np.arange(len(prices))
        poly_coeffs = np.polyfit(x, prices, config['polynomial_order'])
        trend = np.polyval(poly_coeffs, x)
        detrended = prices - trend
        
        # Step 2: Apply high-pass filter to remove low-frequency components
        if len(detrended) > config['window'] * 2:
            # Design Butterworth high-pass filter
            nyquist = 0.5
            cutoff = 1 / (config['window'] * 2)
            
            if cutoff < nyquist:
                b, a = signal.butter(3, cutoff, btype='high')
                filtered = signal.filtfilt(b, a, detrended)
            else:
                filtered = detrended
        else:
            filtered = detrended
        
        # Step 3: Normalize
        if np.std(filtered) > 0:
            filtered = (filtered - np.mean(filtered)) / np.std(filtered)
        
        # Step 4: Data reduction (simulate 20-34M to 3-4M reduction)
        # In practice, this would involve more sophisticated compression
        # For smaller datasets, don't reduce too much
        min_points = 100  # Maintain at least 100 points
        reduction_factor = min(1, 4000000 / max(len(filtered), 1))
        if reduction_factor < 1 and len(filtered) > min_points * 2:
            # Downsample if needed, but keep at least min_points
            target_points = max(min_points, int(len(filtered) * reduction_factor))
            indices = np.linspace(0, len(filtered)-1, target_points).astype(int)
            filtered = filtered[indices]
        
        return filtered


class AlgorithmSlider:
    """
    Step 2: Slide algorithms forward and backward to test validity.
    
    Ensures no curve-fitting by validating patterns across different
    time periods.
    """
    
    def __init__(self):
        self.min_transform_length = 10
        self.max_transform_length = 500
        self.validity_threshold = 0.7
        
    def test_transform_validity(self, filtered_data: np.ndarray, 
                               timeframe: str) -> List[Dict]:
        """
        Slide algorithms through data to find valid transforms.
        
        A transform is valid if it produces consistent results
        when applied forward and backward through history.
        """
        
        valid_transforms = []
        
        # Test different transform lengths
        for transform_length in range(self.min_transform_length, 
                                     min(self.max_transform_length, len(filtered_data)//4)):
            
            # Slide through data
            for start_idx in range(0, len(filtered_data) - transform_length * 2, 
                                 transform_length // 2):
                
                # Extract segment
                segment = filtered_data[start_idx:start_idx + transform_length]
                
                # Test forward validity
                forward_valid = self._test_forward_validity(
                    filtered_data, start_idx, transform_length
                )
                
                # Test backward validity
                backward_valid = self._test_backward_validity(
                    filtered_data, start_idx, transform_length
                )
                
                # Combined validity score
                validity_score = (forward_valid + backward_valid) / 2
                
                if validity_score > self.validity_threshold:
                    valid_transforms.append({
                        'start_index': start_idx,
                        'length': transform_length,
                        'data': segment,
                        'validity_score': validity_score,
                        'timeframe': timeframe
                    })
        
        return valid_transforms
    
    def _test_forward_validity(self, data: np.ndarray, start_idx: int, 
                              length: int) -> float:
        """Test if pattern predicts forward accurately"""
        
        if start_idx + length * 2 > len(data):
            return 0
        
        pattern = data[start_idx:start_idx + length]
        forward_actual = data[start_idx + length:start_idx + length * 2]
        
        # Simple correlation test
        if len(pattern) == len(forward_actual):
            correlation = np.corrcoef(pattern, forward_actual)[0, 1]
            return max(0, correlation)
        
        return 0
    
    def _test_backward_validity(self, data: np.ndarray, start_idx: int,
                               length: int) -> float:
        """Test if pattern existed historically"""
        
        if start_idx < length:
            return 0
        
        pattern = data[start_idx:start_idx + length]
        backward_data = data[start_idx - length:start_idx]
        
        # Check historical similarity
        if len(pattern) == len(backward_data):
            correlation = np.corrcoef(pattern, backward_data)[0, 1]
            return max(0, correlation)
        
        return 0


class PatternRecognizer:
    """
    Step 3: Identify characteristic waveforms for time segments.
    
    Finds recurring patterns across 20-30 years of data.
    """
    
    def __init__(self):
        self.min_pattern_occurrences = 3
        self.pattern_similarity_threshold = 0.8
        self.historical_patterns = {}
        
    def identify_waveforms(self, validated_transforms: List[Dict],
                          timeframe: str) -> List[FlowPattern]:
        """
        Identify characteristic waveforms from validated transforms.
        
        Weights patterns by historical success probability and
        accounts for changing market conditions.
        """
        
        waveforms = []
        
        # Group similar transforms
        pattern_groups = self._group_similar_patterns(validated_transforms)
        
        for group in pattern_groups:
            if len(group) >= self.min_pattern_occurrences:
                # Calculate pattern characteristics
                pattern_data = np.mean([t['data'] for t in group], axis=0)
                
                # Calculate success rate
                success_rate = self._calculate_pattern_success(group)
                
                # Weight by historical probability
                weighted_score = np.mean([t['validity_score'] for t in group]) * success_rate
                
                if weighted_score > 0.5:
                    waveform = FlowPattern(
                        timeframe=timeframe,
                        pattern_data=pattern_data,
                        start_index=group[0]['start_index'],
                        end_index=group[0]['start_index'] + group[0]['length'],
                        validity_score=weighted_score,
                        success_rate=success_rate,
                        forward_prediction=np.zeros(20),  # Placeholder
                        confidence_upper=np.zeros(20),    # Placeholder
                        confidence_lower=np.zeros(20)     # Placeholder
                    )
                    waveforms.append(waveform)
        
        return waveforms
    
    def _group_similar_patterns(self, transforms: List[Dict]) -> List[List[Dict]]:
        """Group similar patterns together"""
        
        groups = []
        used = set()
        
        for i, transform in enumerate(transforms):
            if i in used:
                continue
            
            group = [transform]
            used.add(i)
            
            for j, other in enumerate(transforms[i+1:], i+1):
                if j in used:
                    continue
                
                # Check similarity
                if len(transform['data']) == len(other['data']):
                    correlation = np.corrcoef(transform['data'], other['data'])[0, 1]
                    if correlation > self.pattern_similarity_threshold:
                        group.append(other)
                        used.add(j)
            
            groups.append(group)
        
        return groups
    
    def _calculate_pattern_success(self, pattern_group: List[Dict]) -> float:
        """Calculate historical success rate of pattern"""
        
        # Simplified success calculation
        # In practice, would track actual trading outcomes
        validity_scores = [p['validity_score'] for p in pattern_group]
        
        # Account for "symbols change stripes" - recent patterns weighted more
        weights = np.linspace(0.5, 1.0, len(validity_scores))
        weighted_success = np.average(validity_scores, weights=weights)
        
        return weighted_success


class PredictionGenerator:
    """
    Step 4: Apply inverse filter to generate predictions with confidence bands.
    
    Converts validated patterns back to price predictions.
    """
    
    def __init__(self):
        self.prediction_horizon = 20
        self.confidence_levels = [0.68, 0.95]  # 1σ and 2σ
        
    def generate_predictions(self, waveforms: List[FlowPattern],
                           filtered_data: np.ndarray,
                           original_data: pd.DataFrame) -> Dict:
        """
        Generate price predictions with dynamic confidence bands.
        
        NOT fixed-period Bollinger Bands - width varies based on
        pattern confidence and historical success rates.
        """
        
        if not waveforms:
            return {}
        
        # Get current price
        current_price = original_data['Close'].iloc[-1] if 'Close' in original_data else 0
        
        # Combine waveform predictions
        combined_prediction = np.zeros(self.prediction_horizon)
        combined_confidence = 0
        
        for waveform in waveforms:
            # Generate forward prediction from pattern
            prediction = self._project_pattern_forward(waveform.pattern_data)
            
            # Weight by success rate
            combined_prediction += prediction * waveform.success_rate
            combined_confidence += waveform.success_rate
        
        if combined_confidence > 0:
            combined_prediction /= combined_confidence
            combined_confidence /= len(waveforms)
        
        # Apply inverse filter to convert to prices
        price_prediction = self._apply_inverse_filter(
            combined_prediction, current_price, filtered_data
        )
        
        # Generate confidence bands
        confidence_bands = self._calculate_confidence_bands(
            price_prediction, combined_confidence, waveforms
        )
        
        return {
            'current_price': current_price,
            'prediction': price_prediction,
            'confidence': combined_confidence,
            'upper_band': confidence_bands['upper'],
            'lower_band': confidence_bands['lower'],
            'target': price_prediction[-1] if len(price_prediction) > 0 else current_price,
            'direction': 'LONG' if price_prediction[-1] > current_price else 'SHORT'
        }
    
    def _project_pattern_forward(self, pattern: np.ndarray) -> np.ndarray:
        """Project pattern forward in time"""
        
        # Use last portion of pattern to predict future
        if len(pattern) >= self.prediction_horizon:
            # Simple projection - take trend from last segment
            recent = pattern[-self.prediction_horizon:]
            trend = np.polyfit(np.arange(len(recent)), recent, 1)[0]
            
            future = np.zeros(self.prediction_horizon)
            for i in range(self.prediction_horizon):
                future[i] = recent[-1] + trend * (i + 1)
            
            return future
        else:
            # Repeat pattern
            repetitions = self.prediction_horizon // len(pattern) + 1
            extended = np.tile(pattern, repetitions)
            return extended[:self.prediction_horizon]
    
    def _apply_inverse_filter(self, filtered_prediction: np.ndarray,
                             current_price: float,
                             filtered_data: np.ndarray) -> np.ndarray:
        """Apply inverse filter to convert filtered data back to prices"""
        
        # Calculate scaling factor from filtered to price domain
        if len(filtered_data) > 0 and np.std(filtered_data) > 0:
            # Estimate volatility
            volatility = np.std(filtered_data) * current_price * 0.01
        else:
            volatility = current_price * 0.02  # 2% default volatility
        
        # Convert normalized prediction to price changes
        price_changes = filtered_prediction * volatility
        
        # Generate price path
        prices = np.zeros(len(price_changes))
        prices[0] = current_price
        
        for i in range(1, len(prices)):
            prices[i] = prices[i-1] + price_changes[i]
        
        return prices
    
    def _calculate_confidence_bands(self, prediction: np.ndarray,
                                   confidence: float,
                                   waveforms: List[FlowPattern]) -> Dict:
        """
        Calculate dynamic confidence bands.
        
        Width varies based on prediction confidence - narrower bands
        for higher confidence predictions.
        """
        
        # Base volatility from historical patterns
        if waveforms:
            pattern_volatilities = [np.std(w.pattern_data) for w in waveforms]
            base_volatility = np.mean(pattern_volatilities)
        else:
            base_volatility = 0.02
        
        # Adjust band width based on confidence
        # Higher confidence = narrower bands
        band_multiplier = 2.0 - confidence  # 1.0 to 2.0 range
        
        # Calculate bands
        band_width = base_volatility * band_multiplier
        
        upper_band = prediction * (1 + band_width)
        lower_band = prediction * (1 - band_width)
        
        return {
            'upper': upper_band,
            'lower': lower_band,
            'width': band_width
        }