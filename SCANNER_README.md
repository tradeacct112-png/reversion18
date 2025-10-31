# Market Scanner - Newcomer Detection System

## Overview

The Market Scanner is a **separate streaming system** that continuously monitors the **top 50 stocks by volume** and alerts you when NEW stocks meet your momentum criteria. This helps you discover great stocks you haven't looked into yet, preventing you from being blindsided by opportunities.

## Key Features

✅ **Dynamic Top 50 by Volume** - Continuously updates the list of top 50 stocks based on current trading volume  
✅ **Newcomer Detection** - Alerts only when NEW stocks qualify (won't spam you about stocks already on your radar)  
✅ **Extended Hours Support** - Scans during pre-market (4 AM - 9:30 AM ET) and after-hours (4 PM - 8 PM ET)  
✅ **Standalone System** - Runs independently from main.py  
✅ **Desktop Notifications** - Pop-up alerts when momentum plays are detected  
✅ **Audio Alerts** - Beep sound when newcomers are found  

## How to Run

### Launch the Scanner

#### Windows (Recommended)
```cmd
scanner_launch.bat
```

#### All Platforms
```bash
# Run the standalone scanner
uv run python scanner_launcher.py
```

or

```bash
# Make it executable first
chmod +x scanner_launcher.py

# Then run directly
./scanner_launcher.py
```

### Stop the Scanner

Press `Ctrl+C` to stop the scanner gracefully.

## How It Works

### 1. **Dynamic Volume Scanning**
Every minute, the scanner:
- Fetches current volume data for popular stocks
- Sorts them by volume to find the most active stocks
- Selects the **top 50 by volume** for scanning
- This list changes throughout the day as market activity shifts

### 2. **Qualification Criteria**
A stock qualifies when it meets ALL of these:
- **Price Range**: $1.50 - $10.00
- **Volume**: Minimum 750,000 shares traded
- **Intraday Gain**: At least 12% above opening price

### 3. **Newcomer Detection**
- Tracks which stocks have already qualified
- Only alerts you when a **NEW** stock qualifies
- Prevents duplicate alerts for the same stock
- Automatically removes stocks that no longer qualify

### 4. **Extended Hours Support**
The scanner works during:
- **Pre-Market**: 4:00 AM - 9:30 AM ET
- **Regular Hours**: 9:30 AM - 4:00 PM ET
- **After-Hours**: 4:00 PM - 8:00 PM ET
- **Closed**: Waits during weekends and overnight

## Configuration

You can adjust the scanner settings in `scanner_launcher.py`:

```python
# Price range
scanner.config['min_price'] = 1.50
scanner.config['max_price'] = 10.00

# Minimum volume
scanner.config['min_volume'] = 750_000

# Minimum gain percentage
scanner.config['min_intraday_gain_pct'] = 12.0

# Scan interval (seconds)
scanner.config['scan_interval_seconds'] = 60

# Number of stocks to scan (top N by volume)
scanner.config['top_n_stocks'] = 50

# Extended hours scanning
scanner.config['scan_extended_hours'] = True
scanner.config['premarket_start_hour'] = 4   # 4 AM ET
scanner.config['afterhours_end_hour'] = 20   # 8 PM ET
```

## Example Output

```
============================================================
🔍 MARKET SCANNER STARTED - Newcomer Detection
============================================================
Criteria: $1.5-$10.0, Vol>750,000, Gain>12.0%
Scanning: Top 50 stocks by volume
Extended Hours: Enabled
============================================================

📊 Scan #1 - Regular Market Hours
🆕 NEWCOMER: TSLA $8.45 (+15.3%, 1,250,000 vol)

============================================================
🔥 NEW MOMENTUM PLAY DETECTED! (Regular Market Hours)
Symbol: TSLA
Price: $8.45
Gain: +15.3%
Volume: 1,250,000
Time: 10:45:23
============================================================

✅ Scan complete: 3 qualified, 1 newcomers, 2.3s, Uptime: 15m

📊 Scan #2 - Regular Market Hours
🆕 NEWCOMER: AMD $7.12 (+18.7%, 980,000 vol)
...
```

## Running Both Systems

You can run **both** the main application and the scanner simultaneously:

### Terminal 1: Main Application
```bash
uv run python main.py
```

### Terminal 2: Market Scanner
```bash
uv run python scanner_launcher.py
```

This gives you:
- **Main App**: Track your selected stocks with full analysis
- **Scanner**: Discover new opportunities you're not watching

## Data Source

The scanner uses a **dual-source system** for maximum reliability:

### Primary: Questrade API
- More accurate and reliable data
- Real-time quotes during market hours
- Professional-grade market data
- Requires refresh token (uses same token as main app)

### Fallback: yfinance (Yahoo Finance)
- Automatically used if Questrade unavailable
- No API keys required - completely free
- Good for testing and backup

The scanner automatically tries Questrade first, then falls back to yfinance if needed - you get the best of both worlds!

## Limitations

1. **Top 50 Focus**: Scans only the top 50 stocks by volume (not all 8,000+ stocks)
   - This is intentional to find the most liquid, active opportunities
   - The top 50 list updates dynamically throughout the day

2. **60-Second Interval**: Scans every 60 seconds by default
   - Prevents API rate limiting
   - Can be adjusted in configuration

3. **No Sector Filtering**: Currently scans all sectors
   - Can be customized in the code if needed

4. **Weekend/Night**: Scanner waits when markets are closed
   - Resumes automatically when markets reopen

## Troubleshooting

### Scanner says "Markets Closed"
- Check the time - markets may actually be closed
- Verify extended hours settings if scanning outside regular hours

### No newcomers detected
- Criteria may be too strict - try lowering `min_intraday_gain_pct`
- Check that stocks in top 50 meet your price range
- Volume threshold may be too high for current market conditions

### API errors
- Wait a few minutes and restart the scanner
- yfinance may have temporary issues

## Summary

The Market Scanner is your automated watchdog for finding momentum plays you're not actively watching. It runs independently, scans the most active stocks, and alerts you only when NEW opportunities appear - so you'll never be blindsided by a great setup again.

Happy trading! 🚀
