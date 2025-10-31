# SpikeTrade - Sophisticated Spike Trading Application

## Overview
SpikeTrade is a machine learning-powered trading signal analysis system that implements intelligent spike filtering with standard deviation-based cooldown override to prevent multiple trades from piggybacking off the same market spike. Includes a separate market scanner system for discovering new momentum opportunities.

## Recent Changes

### October 31, 2025 - Market Scanner Implementation
- **Market Scanner Module**: Created `src/market_scanner.py` for newcomer detection
- **Standalone Launcher**: `scanner_launcher.py` runs independently from main application
- **Dual Data Sources**: Uses Questrade API (primary) with yfinance fallback for reliability
- **Dynamic Top 50 Scanning**: Continuously updates list of top 50 stocks by volume
- **Extended Hours Support**: Scans during pre-market (4 AM - 9:30 AM) and after-hours (4 PM - 8 PM)
- **Newcomer Detection**: Only alerts on NEW stocks meeting criteria (prevents duplicate alerts)
- **Desktop Notifications**: Integrates with system notifications for momentum play alerts
- **Configurable Criteria**: Price range ($1.50-$10.00), volume (750k+), gain (12%+)
- **Windows Batch File**: Created `scanner_launch.bat` for easy Windows launching
- **Documentation**: Created SCANNER_README.md with full usage instructions

### October 30, 2025 - Replit Environment Setup
- **Logo Removed**: Removed logo image loading to ensure warmup data points field is visible
- **VNC Workflow**: Configured GUI application to run via VNC (Virtual Network Computing)
- **Dependencies**: All Python packages managed via uv package manager
- **Workflow Command**: `uv run python main.py` ensures proper virtual environment activation

### October 30, 2025 - Performance & Configuration Fixes (Replit Setup)
- **Warmup Data Points Dynamic Update**: Added `update_min_warmup_points()` method to WarmupTracker and `update_warmup_points()` to MultiTickerManager
  - Users can now change warmup_data_points without reconnecting
  - Settings automatically update the warmup tracker when loaded
  - Parameter validated and range-checked (10-500 points)
- **Backtest Performance Optimization**: Replaced `df.iterrows()` with `df.itertuples()` in TradeSimulator.process_signals()
  - Achieves ~100x speed improvement for backtesting large datasets
  - Reduced 30-second backtests to sub-second performance
  - Uses namedtuple attribute access with safe getattr() defaults
- **Config Validator Enhancement**: Added warmup_data_points to TradingConfig dataclass with full validation

### October 30, 2025 - Trend Sequence Analysis ML Enhancement
- **Trend Window Manager**: Analyzes larger bodies of spikes over configurable time windows (30min, 2h, 6h)
- **Trend Direction Detection**: Automatically identifies up/down/sideways market trends based on cumulative price movement
- **Root Spike Identification**: Detects spikes that initiate major price movements (>1.5% movement threshold)
- **Piggyback Classification**: Identifies spikes following the root in the same direction
- **Exhaustion Pattern Detection**: Recognizes when consecutive piggybacks (>5) indicate trend exhaustion
- **Failure Pattern Detection**: Detects trend reversals when spikes go against the established direction
- **Three New ML Models**:
  - `trend_direction_classifier`: Predicts trend direction (up/down)
  - `piggyback_phase_classifier`: Identifies exhaustion vs healthy continuation
  - `failure_predictor`: Predicts imminent trend reversals
- **Smart Signal Filtering**: 
  - Always permits root spikes (start of movements)
  - Allows early piggybacks (1-3 consecutive)
  - Blocks exhausted piggybacks and failure patterns
  - ML-enhanced predictions when trained data available
- **Enhanced SpikeRecord Fields**: Added trend_phase, window_id, cumulative_return, exhaustion_score, consecutive_piggyback_count, trend_direction, failure_risk_score

### October 30, 2025 - Configuration Tab Reorganization by Signal Rules
- **Reorganized Configuration tab**: Parameters now grouped by their corresponding signal rules for better organization
- **Enable checkboxes integrated**: Each signal rule section includes its enable/disable checkbox from Signal Rules tab
- **Parameter grouping structure**: Each section contains Period, Standard Deviation, Threshold, and other pertinent variables
- **Signal rule sections**: Price ROC, RSI ROC, OBV ROC, MFI ROC, %B ROC, VWAP ROC spikes, plus technical indicators and filters
- **Standalone parameter groups**: Trading Settings, Data Collection, and Signal Probability Thresholds remain in separate sections
- **Two-way synchronization**: Enable checkboxes in Configuration tab synchronize with Signal Rules tab

### October 25, 2025 - Standard Deviation Cooldown Override Implementation
- **Added intelligent spike filtering**: Prevents multiple trades from the same spike using standard deviation comparison
- **Configuration parameter**: `spike_cooldown_stddev_threshold` (range: 0.5-10.0σ, default: 2.0σ)
- **Prototypical spike tracking**: Dual system tracks both settings-based and ML-enhanced spike characteristics
- **Conservative fallback**: Requires minimum 5 historical samples before allowing stddev-based overrides
- **Comprehensive logging**: All cooldown blocks and overrides logged with detailed metrics

## Project Architecture

### Core Components

#### Configuration System (`src/config_validator.py`)
- Validates and converts trading configuration parameters
- Enforces type safety and range validation
- Includes spike_cooldown_stddev_threshold parameter (0.5-10.0 range)
- Supports legacy parameter migration

#### Spike Analysis Engine (`src/spike_analyzer.py`)
- **SpikeAnalysisConfig**: Configuration for spike analysis parameters
- **SpikeQualityGate**: Intelligent spike filtering with cooldown override
  - Tracks prototypical spikes (rolling 100-spike baseline)
  - Z-score based standard deviation comparison
  - Conservative minimum 5-sample requirement
  - Dual data source: settings-based + ML-enhanced
- **SpikeAnalyzer**: Main analysis engine with ML models
  - RandomForest classifiers for quality, root spike, and combination detection
  - Synergy and anti-pattern recognition
  - Market data history tracking

#### Trading Components
- **QuestradeClient** (`src/questrade_client.py`): Broker API integration
- **AutomaticSpikeLabeler** (`src/spike_labeler.py`): ML training data generation
- **TradeTracker** (`src/trade_tracker.py`): Trade lifecycle management

### Key Features

1. **Spike Cooldown Override Mechanism**
   - Prevents duplicate trades from the same spike
   - Cooldown period (default: 5 minutes from `spike_reuse_cooldown_minutes`)
   - Override only when new spike exceeds previous by X standard deviations
   - Uses z-score comparison: `(new_spike_z - previous_spike_z) >= threshold`

2. **Prototypical Spike System**
   - Maintains rolling statistics for each (symbol, spike_type) pair
   - Stores last 100 spike magnitudes
   - Calculates mean and standard deviation
   - Can be enhanced with ML-learned characteristics
   - Sources: 'settings', 'ml', or 'ml_enhanced'

3. **Conservative Override Logic**
   - Requires minimum 5 historical samples
   - Validates stddev > 0.01 to avoid division issues
   - Returns 0.0 (no override) when insufficient data
   - Prevents false overrides during warm-up period

### Configuration

#### trading_settings.json
```json
{
  "params": {
    "spike_reuse_cooldown_minutes": 5,
    "spike_cooldown_stddev_threshold": 2.0,
    ...
  }
}
```

- **spike_reuse_cooldown_minutes**: Base cooldown period (default: 5 minutes)
- **spike_cooldown_stddev_threshold**: Standard deviations required to override (0.5-10.0, default: 2.0)

## User Preferences
- Conservative approach to spike filtering (avoid false positives)
- Comprehensive logging for debugging and analysis
- Configuration-driven behavior (avoid hard-coded values)
- Machine learning enhanced when training data available

## Development Guidelines

### Installing Dependencies
```bash
# Python packages managed via uv
uv add numpy pandas scikit-learn matplotlib requests yfinance
```

### Running Validation
```bash
python3 validate.py
```

### Testing Spike Filtering
```bash
python3 demo_spike_filtering.py
```

### Project Structure
```
src/
├── config_validator.py    # Configuration validation
├── spike_analyzer.py       # Spike analysis engine
├── questrade_client.py     # Broker integration
├── spike_labeler.py        # ML training
└── trade_tracker.py        # Trade management

trading_settings.json        # Configuration file
validate.py                  # Dependency validation
demo_spike_filtering.py      # Demo script
```

## Technical Notes

### Spike Filtering Algorithm
1. First spike on a (symbol, spike_type) pair → registers and starts cooldown
2. Subsequent spikes during cooldown → compared against prototypical spike
3. Z-score calculation: `(magnitude - mean) / stddev`
4. Override condition: `new_z - previous_z >= threshold`
5. Prototypical statistics updated with each registered spike

### Warm-up Period
- System requires 5 spikes minimum before stddev-based overrides activate
- During warm-up, only cooldown expiration allows new spikes
- This prevents false overrides with unstable statistics

### ML Enhancement
- When ML models are trained, prototypical spikes can be updated via:
  ```python
  analyzer.quality_gate.update_prototypical_spike_from_ml(
      symbol, spike_type, ml_mean, ml_stddev
  )
  ```

## Future Enhancements
- Expose minimum sample count (currently 5) as tunable config parameter
- Add regression tests for sparse-history edge cases
- Document warm-up requirement in operator guides
