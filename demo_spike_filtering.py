#!/usr/bin/env python3
"""
SpikeTrade Spike Filtering Demo

Demonstrates the standard deviation-based cooldown override mechanism.
Shows how the configuration parameter is properly integrated.
"""

import sys
import logging
import json
from datetime import datetime

from src.config_validator import ConfigValidator
from src.spike_analyzer import SpikeAnalyzer, SpikeAnalysisConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)

def main():
    print("=" * 70)
    print("  SpikeTrade - Spike Cooldown Configuration Demo")
    print("=" * 70)
    print()
    
    validator = ConfigValidator()
    
    with open("trading_settings.json", 'r') as f:
        settings = json.load(f)
    
    params = settings.get("params", settings)
    config_dict, warnings = validator.validate_and_convert(params)
    
    if warnings:
        print("⚠️ Configuration warnings:")
        for warning in warnings:
            print(f"   {warning}")
        print()
    
    spike_config = SpikeAnalysisConfig()
    
    print("📊 Configuration Loaded from trading_settings.json:")
    print(f"   - Spike Cooldown Period: {config_dict.get('spike_reuse_cooldown_minutes', 5)} minutes")
    print(f"   - StdDev Override Threshold: {config_dict.get('spike_cooldown_stddev_threshold', 1.5)}σ")
    print(f"   - Min Strength Increase (Legacy): {config_dict.get('min_strength_increase_pct', 20)}%")
    print()
    
    print("🔬 Testing Configuration Integration:")
    print("-" * 70)
    print()
    
    stddev_from_config = config_dict.get('spike_cooldown_stddev_threshold', 1.5)
    
    analyzer1 = SpikeAnalyzer(spike_config, spike_cooldown_stddev_threshold=stddev_from_config)
    
    print(f"Test 1: SpikeAnalyzer created with config value")
    print(f"   Config value: {stddev_from_config}σ")
    print(f"   Analyzer threshold: {analyzer1.spike_cooldown_stddev_threshold}σ")
    print(f"   Quality gate threshold: {analyzer1.quality_gate.spike_cooldown_stddev_threshold}σ")
    print(f"   ✓ {'PASS' if analyzer1.spike_cooldown_stddev_threshold == stddev_from_config else 'FAIL'}")
    print()
    
    custom_threshold = 3.5
    analyzer2 = SpikeAnalyzer(spike_config, spike_cooldown_stddev_threshold=custom_threshold)
    
    print(f"Test 2: SpikeAnalyzer created with custom value ({custom_threshold}σ)")
    print(f"   Analyzer threshold: {analyzer2.spike_cooldown_stddev_threshold}σ")
    print(f"   Quality gate threshold: {analyzer2.quality_gate.spike_cooldown_stddev_threshold}σ")
    print(f"   ✓ {'PASS' if analyzer2.spike_cooldown_stddev_threshold == custom_threshold else 'FAIL'}")
    print()
    
    analyzer3 = SpikeAnalyzer(spike_config)
    
    print(f"Test 3: SpikeAnalyzer created with no explicit parameter")
    print(f"   Expected: 2.0σ (from SpikeAnalysisConfig default)")
    print(f"   Analyzer threshold: {analyzer3.spike_cooldown_stddev_threshold}σ")
    print(f"   Quality gate threshold: {analyzer3.quality_gate.spike_cooldown_stddev_threshold}σ")
    print(f"   ✓ {'PASS' if analyzer3.spike_cooldown_stddev_threshold == 2.0 else 'FAIL'}")
    print()
    
    print("-" * 70)
    print()
    
    print("📋 How the StdDev Cooldown Override Works:")
    print()
    print("  1. When a spike is registered, a cooldown period begins")
    print(f"     (default: {config_dict.get('spike_reuse_cooldown_minutes', 5)} minutes)")
    print()
    print("  2. New spikes during cooldown are evaluated against a")
    print("     'prototypical spike' using z-score comparison")
    print()
    print("  3. Cooldown is overridden ONLY if the new spike is")
    print(f"     {stddev_from_config}σ stronger than the previous spike")
    print()
    print("  4. The prototypical spike is updated with each registered spike,")
    print("     creating a rolling baseline (last 100 spikes)")
    print()
    print("  5. When ML training data is available, it enhances the")
    print("     prototypical spike statistics for more accurate filtering")
    print()
    
    print("=" * 70)
    print("✅ Configuration Integration Test Complete!")
    print("=" * 70)
    print()
    print("💡 To change the stddev threshold, edit trading_settings.json:")
    print('   "spike_cooldown_stddev_threshold": 2.0  (range: 0.5 - 10.0)')
    print()

if __name__ == "__main__":
    main()
